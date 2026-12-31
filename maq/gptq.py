"""GPTQ baseline (Frantar et al., ICLR 2023) in this package's quantized format.

The storage format is identical to every other condition, so only the rounding differs:

* the same 192 linear layers (embeddings, tied head, biases and norms stay floating point);
* per output channel, groups of ``group_size`` inputs with one FP16 scale per group;
* symmetric codes in [-qmax, qmax], scale = max|w| / qmax of the *error-updated* group;
* the same nibble-packed checkpoint, written by ``CalibratedLinear.to_packed``.

Settings (fixed before any output was seen): damping 0.01 of the mean Hessian diagonal,
block size = group size, no activation reordering. Transformer blocks are quantized in
order (encoder layers, then decoder layers); the Hessians of a block are collected with
every earlier block already quantized and the block itself in floating point. The
calibration data are the teacher-consistent training contrasts that P, S and G use,
with all four contexts of each contrast, teacher-forced one context at a time.
GPTQ is deterministic for fixed data, so it has no calibration seed.
"""
import time
import torch
from .quant import CalibratedLinear, quant_enabled
from .scoring import contexts, encode


@torch.no_grad()
def gptq_layer(weight, hessian, group_size, qmax, damp=0.01):
    """Quantize one weight matrix. Returns (dequantized weight, per-group FP16 scales).

    ``weight`` is [out, in]; ``hessian`` is [in, in] (any positive scale).
    The returned weight equals codes * scales exactly, with codes in [-qmax, qmax].
    """
    W = weight.detach().float().clone()
    rows, cols = W.shape
    if cols % group_size:
        raise ValueError("GPTQ baseline expects in_features divisible by group_size.")
    H = hessian.detach().float().clone().to(W.device)
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(cols, device=W.device)
    hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    scales = torch.zeros(rows, cols // group_size, device=W.device)
    block = group_size
    for i1 in range(0, cols, block):
        i2 = i1 + block
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        E1 = torch.zeros_like(W1)
        h1 = hinv[i1:i2, i1:i2]
        # Group scale from the error-updated weights, stored exactly as the runtime stores it.
        s = (W1.abs().amax(dim=1) / qmax).clamp_min(1e-6).to(torch.float16).float()
        scales[:, i1 // group_size] = s
        for i in range(block):
            w = W1[:, i]
            q = torch.clamp(torch.round(w / s), -qmax, qmax) * s
            Q1[:, i] = q
            err = (w - q) / h1[i, i]
            W1[:, i:] -= err.unsqueeze(1) * h1[i, i:].unsqueeze(0)
            E1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= E1.matmul(hinv[i1:i2, i2:])
    return Q, scales


def blocks_in_order(model):
    """Encoder layers, then decoder layers (M2M100/NLLB layout)."""
    core = model.get_encoder(), model.get_decoder()
    return [layer for part in core for layer in part.layers]


@torch.no_grad()
def install(module, dequantized, scales):
    """Make a CalibratedLinear export exactly the GPTQ codes and scales (multiplier 1)."""
    if module.padded_in != module.in_features:
        raise ValueError("GPTQ baseline does not support padded groups.")
    module.weight.copy_(dequantized.to(module.weight.dtype))
    module.base_scale.copy_(scales.unsqueeze(-1).to(module.base_scale.dtype))
    module.theta.zero_()  # 0.5 + sigmoid(0) = 1: the learned multiplier stays neutral.


@torch.no_grad()
def gptq_calibrate(model, tokenizer, config, cache, device, damp=0.01):
    started = time.perf_counter()
    pairs = [pair for entry in cache["paired"] if entry["teacher_ranks_both_correct"]
             for pair in contexts(entry["record"])]
    if not pairs:
        raise ValueError("No teacher-consistent calibration contexts for GPTQ.")
    model.eval()
    quant_enabled(model, False)
    blocks = blocks_in_order(model)
    layers = 0
    for block in blocks:
        targets = [m for m in block.modules() if isinstance(m, CalibratedLinear)]
        hessians = {m: torch.zeros(m.in_features, m.in_features, device=m.weight.device)
                    for m in targets}
        counts = {m: 0 for m in targets}

        def hook(module, inputs, output):
            x = inputs[0].detach().reshape(-1, module.in_features).float()
            hessians[module] += x.t().matmul(x)
            counts[module] += x.shape[0]

        handles = [m.register_forward_hook(hook) for m in targets]
        try:
            for pair in pairs:  # one context at a time: no padding enters the Hessians
                batch, _ = encode(tokenizer, [pair], config, device)
                model(**batch, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        for module in targets:
            hessian = hessians[module] * (2.0 / max(counts[module], 1))
            dequantized, scales = gptq_layer(module.weight, hessian, module.group_size,
                                             module.qmax, damp=damp)
            install(module, dequantized, scales)
            module.enabled = True
            layers += 1
        del hessians
    quant_enabled(model, True)
    return {"method": "gptq", "damp": damp, "block_size": "group_size", "act_order": False,
            "sequential": "transformer blocks (encoder, then decoder)",
            "calibration_contexts": len(pairs), "blocks": len(blocks), "layers": layers,
            "teacher_consistent_counts": cache["counts"],
            "teacher_cache_seconds": cache["teacher_seconds"],
            "seconds": time.perf_counter() - started}
