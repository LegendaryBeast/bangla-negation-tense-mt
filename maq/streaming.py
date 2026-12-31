"""Exact chain-rule streaming of semantic gradients, with calibration recovery."""
import math
import os
import random
import time
from pathlib import Path
import torch
from .common import digest
from .quant import calibration_parameters,disable_dropout,quant_enabled
from .scoring import collapsed_kl,contexts,encode,score_logits,semantic_loss


def slice_summary(summary,index,length):
    return {
        "indices":summary["indices"][index:index+1,:length],
        "probabilities":summary["probabilities"][index:index+1,:length],
        "mask":summary["mask"][index:index+1,:length],
        "scores":summary["scores"][index:index+1]
    }


def configure(model,config):
    quant_enabled(model,True)
    disable_dropout(model)
    model.train()
    if config["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        if hasattr(model,"enable_input_require_grads"):
            model.enable_input_require_grads()


def finish(model):
    model.eval()
    if hasattr(model,"gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model,"disable_input_require_grads"):
        model.disable_input_require_grads()


def calibrate_streaming(model,tokenizer,config,cache,variant,seed,device,
                        resume_path=None,step_limit=None):
    configure(model,config)
    parameters=calibration_parameters(model)
    optimizer=torch.optim.Adam(parameters,lr=config["learning_rate"])
    groups={g:[e for e in cache["paired"] if e["teacher_ranks_both_correct"]
               and e["record"]["group"]==g] for g in config["groups"]}
    if any(not value for value in groups.values()):
        raise ValueError("A semantic calibration group has no teacher-consistent examples.")
    signature=digest(config,variant,seed,cache.get("signature","synthetic-smoke"))
    rng=random.Random(seed)
    torch.manual_seed(seed)
    first_step,log,prior_seconds,target_tokens=0,[],0.0,0
    resume_path=Path(resume_path) if resume_path else None
    if resume_path and resume_path.exists():
        state=torch.load(resume_path,map_location="cpu",weights_only=True)
        if state["signature"]!=signature or len(state["theta"])!=len(parameters):
            raise ValueError("Calibration recovery state belongs to another configuration.")
        with torch.no_grad():
            for parameter,value in zip(parameters,state["theta"]):
                parameter.copy_(value.to(parameter.device))
        optimizer.load_state_dict(state["optimizer"])
        first_step=state["step"]
        log=state["log"]
        prior_seconds=state["seconds"]
        target_tokens=state["target_tokens"]
        rng.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if str(device).startswith("cuda") and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(state["cuda_rng"],device=device)
        print(f"Recovered {variant} at step {first_step}/{config['steps']}",flush=True)
    started=time.perf_counter()
    end_step=config["steps"] if step_limit is None else min(config["steps"],first_step+step_limit)
    for step in range(first_step,end_step):
        optimizer.zero_grad(set_to_none=True)
        selected=[]
        for group in config["groups"]:
            entry=rng.choice(cache["ordinary"]) if variant=="o4" else rng.choice(groups[group])
            selected.append((entry["pairs"] if variant=="o4" else contexts(entry["record"]),entry))
        base_values,semantic_values,score_vectors=[],[],[]
        # Forward only: get the complete contrast and its group loss without retaining
        # four vocabulary-logit graphs. Every condition uses the same context budget.
        with torch.no_grad():
            for pairs,entry in selected:
                scores,base=[],0.0
                denominator=float(entry["summary"]["mask"].sum())
                for index,pair in enumerate(pairs):
                    batch,mask=encode(tokenizer,[pair],config,device)
                    output=model(**batch,use_cache=False)
                    summary=slice_summary(entry["summary"],index,mask.shape[1])
                    weight=float(mask.sum())/denominator
                    base+=float(collapsed_kl(output.logits,summary))*weight
                    scores.append(float(score_logits(output.logits,batch["labels"],mask)[0]))
                    target_tokens+=int(mask.sum())
                base_values.append(base)
                score_vectors.append(torch.tensor(scores,dtype=torch.float32))
        # Differentiate the semantic loss with respect to the four scalar scores.
        # Backpropagate those derivatives context by context, at unchanged parameters.
        derivatives=[]
        for index,(_,entry) in enumerate(selected):
            values=score_vectors[index].requires_grad_(True)
            if variant in ["s4","g4"]:
                term=semantic_loss(values,entry["summary"]["scores"],
                    retention=config["retention"],minimum_margin=config["minimum_margin"],
                    contrast_weight=config["contrast_weight"])
                semantic_values.append(float(term.detach()))
                derivatives.append(torch.autograd.grad(term,values)[0])
            else:
                derivatives.append(torch.zeros(4))
        worst=max(range(len(semantic_values)),key=semantic_values.__getitem__) if semantic_values else None
        for group_index,(pairs,entry) in enumerate(selected):
            coefficient=(1/len(selected) if variant=="s4" else
                         1.0 if variant=="g4" and group_index==worst else 0.0)
            denominator=float(entry["summary"]["mask"].sum())
            for index,pair in enumerate(pairs):
                batch,mask=encode(tokenizer,[pair],config,device)
                output=model(**batch,use_cache=False)
                summary=slice_summary(entry["summary"],index,mask.shape[1])
                loss=collapsed_kl(output.logits,summary)*(float(mask.sum())/denominator)/len(selected)
                if coefficient:
                    score=score_logits(output.logits,batch["labels"],mask)[0]
                    loss=loss+config["semantic_weight"]*coefficient*derivatives[group_index][index].to(device)*score
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Non-finite streaming calibration loss.")
                loss.backward()
                target_tokens+=int(mask.sum())
                del output,loss
        # A non-finite norm (e.g. FP16 overflow) would make clipping write NaN scales.
        grad_norm=float(torch.nn.utils.clip_grad_norm_(parameters,1.0))
        if not math.isfinite(grad_norm):
            raise RuntimeError("Non-finite calibration gradient. Check precision/learning rate/data.")
        optimizer.step()
        base=sum(base_values)/len(base_values)
        semantic=(max(semantic_values) if variant=="g4" else
                  sum(semantic_values)/len(semantic_values)) if semantic_values else 0.0
        log.append({"step":step+1,"base":base,"semantic":semantic,
                    "loss":base+config["semantic_weight"]*semantic,"grad_norm":grad_norm})
        if resume_path and ((step+1)%config.get("save_every",5)==0 or step+1==end_step):
            resume_path.parent.mkdir(parents=True,exist_ok=True)
            temporary=resume_path.with_suffix(".tmp")
            torch.save({
                "signature":signature,"step":step+1,
                "theta":[p.detach().cpu() for p in parameters],"optimizer":optimizer.state_dict(),
                "python_rng":rng.getstate(),"torch_rng":torch.get_rng_state(),
                "cuda_rng":torch.cuda.get_rng_state(device) if str(device).startswith("cuda") else None,
                "log":log,"seconds":prior_seconds+time.perf_counter()-started,
                "target_tokens":target_tokens
            },temporary)
            os.replace(temporary,resume_path)
        if (step+1)%5==0 or step+1==end_step:
            print(f"{variant} streaming {step+1}/{config['steps']} loss={log[-1]['loss']:.5f}",flush=True)
    finish(model)
    return {
        "seconds":prior_seconds+time.perf_counter()-started,"steps":end_step,
        "scoring_contexts":end_step*8*len(config["groups"]),
        "gradient_scoring_contexts":end_step*4*len(config["groups"]),
        "context_microbatch_size":1,"target_tokens_processed":target_tokens,
        "log":log,"teacher_consistent_counts":cache["counts"],
        "teacher_cache_seconds":cache["teacher_seconds"],
        "teacher_cache_contexts":cache["teacher_contexts"],
        "recovered_from_step":first_step
    }
