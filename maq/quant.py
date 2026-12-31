"""Transparent W4 linear-layer reference implementation; no optimized int4 kernel."""
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from .common import read_json, write_json


def pack_nibbles(codes):
    flat = codes.to(torch.uint8).flatten()
    if flat.numel() % 2:
        flat = torch.cat([flat, flat.new_zeros(1)])
    return (flat[0::2] | (flat[1::2] << 4)).contiguous()


def unpack_nibbles(packed, count):
    result = torch.stack([packed & 15, packed >> 4], dim=1).flatten()
    return result[:count]


class CalibratedLinear(nn.Module):
    """Frozen weights, one learned clipping/scale multiplier per output channel."""
    def __init__(self, linear, group_size=128, bits=4):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.group_size = group_size
        self.bits = bits
        self.qmax = 2**(bits-1)-1
        self.padded_in = math.ceil(self.in_features/group_size)*group_size
        self.register_buffer("weight", linear.weight.detach())
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach())
        padded = F.pad(self.weight.detach().float(), (0,self.padded_in-self.in_features))
        groups = padded.reshape(self.out_features,-1,group_size)
        self.register_buffer("base_scale", (groups.abs().amax(-1,keepdim=True)/self.qmax).clamp_min(1e-6))
        self.theta = nn.Parameter(torch.zeros(self.out_features,1,1,device=linear.weight.device))
        self.enabled = True

    def scale(self):
        # Same FP16 scale storage as the packed checkpoint; cast is differentiable.
        multiplier = 0.5 + torch.sigmoid(self.theta)
        return (self.base_scale * multiplier).to(torch.float16).float().clamp_min(1e-6)

    def codes_and_scale(self, ste):
        weight = F.pad(self.weight.float(), (0,self.padded_in-self.in_features))
        weight = weight.reshape(self.out_features,-1,self.group_size)
        scale = self.scale()
        values = (weight/scale).clamp(-self.qmax,self.qmax)
        rounded = values + (values.round()-values).detach() if ste else values.round()
        return rounded, scale

    def forward(self, x):
        if not self.enabled:
            return F.linear(x,self.weight,self.bias)
        codes, scale = self.codes_and_scale(ste=torch.is_grad_enabled())
        weight = (codes*scale).reshape(self.out_features,self.padded_in)[:,:self.in_features]
        return F.linear(x,weight.to(x.dtype),self.bias)

    @torch.no_grad()
    def to_packed(self):
        codes, scale = self.codes_and_scale(ste=False)
        result = PackedLinear(self.in_features,self.out_features,self.group_size,
                              self.bias is not None,device=self.weight.device,dtype=self.weight.dtype,qmax=self.qmax)
        result.packed_weight.copy_(pack_nibbles((codes+self.qmax+1).to(torch.uint8)))
        result.scales.copy_(scale.squeeze(-1).to(torch.float16))
        if self.bias is not None:
            result.bias.copy_(self.bias)
        return result


class PackedLinear(nn.Module):
    """Persistent packed weights. Each forward temporarily dequantizes this layer."""
    def __init__(self,in_features,out_features,group_size,has_bias,device=None,dtype=torch.float32,qmax=7):
        super().__init__()
        self.qmax = qmax
        self.in_features,self.out_features = in_features,out_features
        self.group_size = group_size
        self.padded_in = math.ceil(in_features/group_size)*group_size
        count = out_features*self.padded_in
        self.register_buffer("packed_weight",torch.zeros(math.ceil(count/2),dtype=torch.uint8,device=device))
        self.register_buffer("scales",torch.ones(out_features,self.padded_in//group_size,
                                               dtype=torch.float16,device=device))
        self.register_buffer("bias",torch.zeros(out_features,dtype=dtype,device=device) if has_bias else None)

    def forward(self,x):
        codes = unpack_nibbles(self.packed_weight,self.out_features*self.padded_in)
        codes = codes.reshape(self.out_features,-1,self.group_size).to(x.dtype)-(self.qmax+1)
        weight = (codes*self.scales.to(x.dtype).unsqueeze(-1)).reshape(
            self.out_features,self.padded_in)[:,:self.in_features]
        return F.linear(x,weight,self.bias)


def set_child(model,path,module):
    parent_path,_,name = path.rpartition(".")
    parent = model.get_submodule(parent_path) if parent_path else model
    setattr(parent,name,module)


def wrap_model(model,group_size,bits=4):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    head = model.get_output_embeddings() if hasattr(model,"get_output_embeddings") else None
    changed = []
    for name,module in list(model.named_modules()):
        if isinstance(module,nn.Linear) and module is not head:
            set_child(model,name,CalibratedLinear(module,group_size,bits))
            changed.append(name)
    if not changed:
        raise ValueError("No eligible linear layers were found.")
    return changed


def quant_enabled(model,enabled):
    for module in model.modules():
        if isinstance(module,CalibratedLinear):
            module.enabled = enabled


def calibration_parameters(model):
    return [m.theta for m in model.modules() if isinstance(m,CalibratedLinear)]


def disable_dropout(model):
    for module in model.modules():
        for attribute in ["dropout","attention_dropout","activation_dropout","layerdrop"]:
            value = getattr(module,attribute,None)
            if isinstance(value,(float,int)):
                setattr(module,attribute,0.0)
        if isinstance(module,nn.Dropout):
            module.p = 0.0


def resident_bytes(model):
    storages = {}
    for value in list(model.parameters())+list(model.buffers()):
        storage = value.untyped_storage()
        storages[(str(value.device),storage.data_ptr())] = storage.nbytes()
    return sum(storages.values())


@torch.no_grad()
def save_packed(model,tokenizer,destination,metadata):
    destination = Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    specs = []
    for name,module in list(model.named_modules()):
        if isinstance(module,CalibratedLinear):
            packed = module.to_packed()
            specs.append({"name":name,"in_features":module.in_features,
                          "out_features":module.out_features,"group_size":module.group_size,
                          "has_bias":module.bias is not None,"qmax":module.qmax,"weight_bits":module.bits})
            set_child(model,name,packed)
    state, aliases, seen = {}, {}, {}
    # Deduplicate tied embeddings/head instead of serializing them multiple times.
    for name,tensor in model.state_dict().items():
        key = (str(tensor.device),tensor.untyped_storage().data_ptr(),
               tensor.storage_offset(),tuple(tensor.shape),str(tensor.dtype))
        if key in seen:
            aliases[name] = seen[key]
        else:
            seen[key] = name
            state[name] = tensor.detach().cpu().contiguous()
    save_file(state,str(destination/"weights.safetensors"))
    model.config.save_pretrained(destination)
    model.generation_config.save_pretrained(destination)
    if tokenizer is not None:
        tokenizer.save_pretrained(destination)
    manifest = {
        **metadata,"format":"maq-packed-int4-v1","linear_modules":specs,"aliases":aliases,
        "quantized_original_weights":sum(s["in_features"]*s["out_features"] for s in specs),
        "serialized_tensor_bytes":sum(t.numel()*t.element_size() for t in state.values()),
        "weights_file_bytes":(destination/"weights.safetensors").stat().st_size,
        "resident_tensor_bytes":resident_bytes(model),
        "runtime":"reference: layer-wise dequantization followed by floating-point linear",
        "weight_bits":sorted({s["weight_bits"] for s in specs}),
        "code_storage":"one code per 4-bit nibble; 3-bit codes are not bit-packed",
        "unquantized":"embeddings, tied output head, biases, norms, and remaining non-linear tensors"
    }
    write_json(destination/"manifest.json",manifest)
    return manifest


def load_packed(destination,device="cpu",dtype=torch.float32):
    from transformers import AutoConfig,AutoModelForSeq2SeqLM,GenerationConfig
    destination = Path(destination)
    manifest = read_json(destination/"manifest.json")
    config = AutoConfig.from_pretrained(destination,local_files_only=True)
    config._attn_implementation = "eager"
    model = AutoModelForSeq2SeqLM.from_config(config).to(dtype=dtype)
    for spec in manifest["linear_modules"]:
        set_child(model,spec["name"],PackedLinear(
            spec["in_features"],spec["out_features"],spec["group_size"],
            spec["has_bias"],dtype=dtype,qmax=spec.get("qmax",7)))
    state = load_file(str(destination/"weights.safetensors"),device="cpu")
    for alias,canonical in manifest["aliases"].items():
        state[alias] = state[canonical]
    model.load_state_dict(state,strict=True)
    model.generation_config = GenerationConfig.from_pretrained(destination,local_files_only=True)
    # Preserve FP16 scales; .to(device) must not globally cast all packed buffers.
    return model.to(device).eval(),manifest
