"""Blind human evaluation and family-cluster uncertainty estimates."""
import argparse
import collections
import random
from pathlib import Path
import numpy as np
from .common import digest, read_csv, read_json, read_jsonl, write_csv, write_json

LABELS = ["polarity_error","temporal_error","other_meaning_error","unjudgeable"]


def blind(run_dirs,out,seed=42):
    out = Path(out)
    unique,mapping,summaries = {},{},{}
    reference_items = None
    sources = {}
    for directory in run_dirs:
        directory = Path(directory)
        summary = read_json(directory/"summary.json")
        run_key = f"{summary['variant']}_seed{summary['seed']}"
        if run_key in summaries:
            raise ValueError("Duplicate run key. Keep dev, test and natural evaluations separate.")
        summaries[run_key] = summary
        predictions = read_jsonl(directory/"predictions.jsonl")
        ids = {r["item_id"] for r in predictions}
        if len(ids)!=len(predictions):
            raise ValueError("Duplicate item IDs in a run.")
        if reference_items is None:
            reference_items = ids
        elif ids != reference_items:
            raise ValueError("Every condition must translate exactly the same items.")
        for r in predictions:
            if r["item_id"] in sources and sources[r["item_id"]]!=(r["source"],r["reference"]):
                raise ValueError("Source/reference differs between conditions.")
            sources[r["item_id"]] = (r["source"],r["reference"])
            key = digest(r["item_id"],r["translation"])
            # Identical outputs for the same item are judged once across conditions.
            if key not in unique:
                unique[key] = {
                    "review_id":key,"item_id":r["item_id"],"family_id":r["family_id"],
                    "source":r["source"],"reference":r["reference"],"translation":r["translation"],
                    **{k:"" for k in LABELS},"reviewer":"","notes":""
                }
                mapping[key] = []
            mapping[key].append({"run_key":run_key,"item_id":r["item_id"],
                                 "family_id":r["family_id"],"groups":r["groups"]})
    checks = list(summaries.values())
    if len({s["resolved_revision"] for s in checks})!=1:
        raise ValueError("Conditions use different model revisions.")
    if len({s["split"] for s in checks})!=1:
        raise ValueError("Conditions use different evaluation splits.")
    if len({str(s["config"]) for s in checks})!=1:
        raise ValueError("Conditions use different experimental settings.")
    for field in ["dtype","device","gpu"]:
        if len({s.get(field) for s in checks})!=1:
            raise ValueError(f"Conditions differ in {field}; use matched precision and hardware.")
    rows = list(unique.values())
    random.Random(seed).shuffle(rows)
    write_csv(out/"human_blind.csv",rows,[
        "review_id","item_id","family_id","source","reference","translation",
        *LABELS,"reviewer","notes"])
    write_json(out/"private_key.json",{"mapping":mapping,"summaries":summaries})
    print(f"Exported {len(rows)} blinded outputs. Keep private_key.json away from raters.")


def proportion(values):
    return float(np.mean(values)) if values else None


def bootstrap_difference(a,b,items,samples=2000,seed=42):
    by_family = collections.defaultdict(list)
    for item in items:
        by_family[a[item]["family_id"]].append(item)
    families = sorted(by_family)
    if len(families)<2:
        return None
    rng = random.Random(seed)
    differences = []
    for _ in range(samples):
        selected = [item for family in rng.choices(families,k=len(families))
                    for item in by_family[family]]
        differences.append(np.mean([a[i]["critical"]-b[i]["critical"] for i in selected]))
    return {"delta":float(np.mean([a[i]["critical"]-b[i]["critical"] for i in items])),
            "ci95":np.percentile(differences,[2.5,97.5]).tolist(),
            "resampled_families":len(families),"bootstrap_samples":samples,
            "direction":"negative means fewer semantic errors in the first condition"}


def report(review,key_path,out,fp_run,compare):
    private = read_json(key_path)
    mapping = private["mapping"]
    rows = read_csv(review)
    if len({r["review_id"] for r in rows})!=len(rows):
        raise ValueError("Duplicate review IDs.")
    if {r["review_id"] for r in rows}!=set(mapping):
        raise ValueError("The review must cover every blinded output exactly once.")
    blind_path=Path(key_path).parent/"human_blind.csv"
    if blind_path.exists():
        frozen={r["review_id"]:r for r in read_csv(blind_path)}
        for row in rows:
            if any(row.get(k)!=frozen[row["review_id"]][k] for k in
                   ["item_id","family_id","source","reference","translation"]):
                raise ValueError("Blinded output text or identity changed during annotation.")
    outcomes = collections.defaultdict(dict)
    excluded = set()
    for row in rows:
        if not row["reviewer"].strip():
            raise ValueError("Every judgment needs a reviewer identifier.")
        if any(row[k].strip() not in {"0","1"} for k in LABELS):
            raise ValueError("Every error/unjudgeable label must be 0 or 1; blank is not correct.")
        labels = {k:int(row[k]) for k in LABELS}
        if labels["unjudgeable"]:
            excluded.add(row["item_id"])
        critical = int(labels["polarity_error"] or labels["temporal_error"])
        any_error = int(critical or labels["other_meaning_error"])
        for entry in mapping[row["review_id"]]:
            outcomes[entry["run_key"]][entry["item_id"]] = {
                **entry,**labels,"critical":critical,"any_error":any_error
            }
    if fp_run not in outcomes:
        raise ValueError(f"Full-precision run key {fp_run!r} missing.")
    all_items = sorted(set(outcomes[fp_run])-excluded)
    if not all_items:
        raise ValueError("No judgeable items remain.")
    eligible = [i for i in all_items if outcomes[fp_run][i]["any_error"]==0]
    metrics = {}
    for run_key,labels in outcomes.items():
        groups = sorted({g for i in all_items for g in labels[i]["groups"]})
        group_rates = {g:proportion([labels[i]["critical"] for i in all_items
                                    if g in labels[i]["groups"]]) for g in groups}
        metrics[run_key] = {
            "judgeable_items":len(all_items),
            "full_set_semantic_error_rate":proportion([labels[i]["critical"] for i in all_items]),
            "full_set_any_meaning_error_rate":proportion([labels[i]["any_error"] for i in all_items]),
            "fp_correct_items":len(eligible),
            "compression_induced_semantic_errors":sum(labels[i]["critical"] for i in eligible),
            "compression_induced_semantic_error_rate":proportion([labels[i]["critical"] for i in eligible]),
            "group_semantic_error_rates":group_rates,
            "worst_group_semantic_error_rate":max(group_rates.values()) if group_rates else None,
            "polarity_error_rate":proportion([labels[i]["polarity_error"] for i in all_items]),
            "temporal_error_rate":proportion([labels[i]["temporal_error"] for i in all_items]),
            "other_meaning_error_rate":proportion([labels[i]["other_meaning_error"] for i in all_items]),
            "automatic_and_runtime":private["summaries"][run_key]
        }
    differences = {}
    for candidate,baseline in compare:
        if candidate not in outcomes or baseline not in outcomes:
            raise ValueError(f"Comparison keys missing: {candidate}, {baseline}")
        differences[f"{candidate}_minus_{baseline}"] = {
            "full_set":bootstrap_difference(outcomes[candidate],outcomes[baseline],all_items),
            "fp_correct_subset":bootstrap_difference(outcomes[candidate],outcomes[baseline],eligible)
                if eligible else None
        }
    result = {"metrics":metrics,"differences":differences,
              "excluded_unjudgeable_items":sorted(excluded),
              "primary_metric":"compression-induced polarity/time errors among FP meaning-correct items",
              "limitations":"Pilot uncertainty is exploratory. Human agreement must be audited separately."}
    write_json(Path(out)/"human_report.json",result)
    for key,value in metrics.items():
        print(key, "semantic errors",value["full_set_semantic_error_rate"],
              "compression-induced",value["compression_induced_semantic_errors"],
              "/",value["fp_correct_items"])


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action",required=True)
    p = sub.add_parser("blind")
    p.add_argument("--runs",nargs="+",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--seed",type=int,default=42)
    p = sub.add_parser("report")
    p.add_argument("--review",required=True)
    p.add_argument("--key",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--fp-run",default="fp_seed42")
    p.add_argument("--compare",action="append",default=[],
                   help="candidate:baseline, e.g. g4_seed42:p4_seed42")
    args = parser.parse_args()
    if args.action=="blind":
        blind(args.runs,args.out,args.seed)
    else:
        comparisons = [tuple(v.split(":")) for v in args.compare]
        if any(len(pair)!=2 for pair in comparisons):
            raise ValueError("--compare must contain candidate:baseline.")
        report(args.review,args.key,args.out,args.fp_run,comparisons)


if __name__=="__main__":
    main()
