import torch
from torch.nn import functional as F


def contexts(contrast):
    # Matrix order: correct x/y, mismatch x/y', mismatch x'/y, correct x'/y'.
    return [(contrast["x"],contrast["y"]), (contrast["x"],contrast["y_alt"]),
            (contrast["x_alt"],contrast["y"]), (contrast["x_alt"],contrast["y_alt"])]


def encode(tokenizer,pairs,config,device):
    sources,targets = zip(*pairs)
    inputs = tokenizer(list(sources),padding=True,truncation=False,return_tensors="pt")
    target = tokenizer(text_target=list(targets),padding=True,truncation=False,return_tensors="pt")
    if inputs["input_ids"].shape[1] > config["max_source_tokens"]:
        raise ValueError("Source exceeds token limit. Increase frozen limit or review the item.")
    if target["input_ids"].shape[1] > config["max_target_tokens"]:
        raise ValueError("Target exceeds token limit. Increase frozen limit or review the item.")
    labels = target["input_ids"].clone()
    labels[target["attention_mask"]==0] = -100
    mask = target["attention_mask"].bool()
    for special in tokenizer.all_special_ids:
        mask &= target["input_ids"] != special
    if not bool(mask.any(-1).all()):
        raise ValueError("A target has no non-special tokens.")
    return {**{k:v.to(device) for k,v in inputs.items()},"labels":labels.to(device)},mask.to(device)


def score_logits(logits,labels,mask):
    # Length-normalized lexical log likelihood. Excludes fixed language tags and padding.
    log_z = torch.logsumexp(logits.float(),dim=-1)
    selected = logits.gather(-1,labels.clamp_min(0).unsqueeze(-1)).squeeze(-1).float()
    return ((selected-log_z)*mask).sum(-1)/mask.sum(-1)


def margins(scores):
    return torch.stack([scores[0]-scores[1],scores[3]-scores[2]])


def semantic_loss(scores,teacher,retention=0.8,minimum_margin=0.02,contrast_weight=0.1):
    m = margins(scores)
    teacher_m = margins(teacher)
    required = torch.maximum(teacher_m*retention,teacher_m.new_full((2,),minimum_margin))
    ranking = F.relu(required-m).mean()
    # C = s(x,y)+s(x',y')-s(x,y')-s(x',y), with both margins constrained separately.
    contrast_scale = teacher_m.sum().abs().clamp_min(0.25)
    contrast = F.smooth_l1_loss(m.sum()/contrast_scale,teacher_m.sum()/contrast_scale)
    return ranking+contrast_weight*contrast


def teacher_summary(logits,labels,mask,top_k):
    log_z = torch.logsumexp(logits.float(),dim=-1)
    values,indices = logits.float().topk(min(top_k,logits.shape[-1]-1),dim=-1)
    probabilities = (values-log_z.unsqueeze(-1)).exp()
    return {"indices":indices.cpu(),"probabilities":probabilities.cpu(),
            "mask":mask.cpu(),"scores":score_logits(logits,labels,mask).cpu()}


def collapsed_kl(logits,summary):
    """Teacher KL over top-k tokens plus one residual bucket, not full-vocab KL."""
    indices = summary["indices"].to(logits.device)
    p = summary["probabilities"].to(logits.device).float()
    mask = summary["mask"].to(logits.device)
    log_z = torch.logsumexp(logits.float(),dim=-1)
    log_q = logits.gather(-1,indices).float()-log_z.unsqueeze(-1)
    p_rest = (1-p.sum(-1)).clamp_min(1e-7)
    q_rest = (1-log_q.exp().sum(-1)).clamp_min(1e-7)
    divergence = (p*(p.clamp_min(1e-7).log()-log_q)).sum(-1)
    divergence += p_rest*(p_rest.log()-q_rest.log())
    return (divergence*mask).sum()/mask.sum()
