"""Recompute the paper's main results from the files in this repository.

Prints, for each bit width and test set, the compression-induced semantic error rate (CSER),
the full-set error rates, chrF++ and exact McNemar tests, and then the agreement of the two raters.

usage: python analysis/results.py        (needs sacrebleu)
"""
import csv
import json
from math import comb
from pathlib import Path
from statistics import mean

from sacrebleu.metrics import CHRF

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"FP": ["fp_seed42"], "R": ["r4_seed42"], "Q": ["q4_seed42"],
        **{c: [f"{c.lower()}4_seed{s}" for s in (42, 43, 44)] for c in "OPSG"}}


def read(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def semantic(row):
    return row["polarity_error"] == "1" or row["temporal_error"] == "1"


def any_error(row):
    return semantic(row) or row["other_meaning_error"] == "1"


def judgments(bits, split):
    """run -> item_id -> judged row, without the items marked unjudgeable."""
    rows, table = read(ROOT / f"judgments/{bits}_{split}.csv"), {}
    invalid = {r["item_id"] for r in rows if r["unjudgeable"] == "1"}
    for row in rows:
        if row["item_id"] not in invalid:
            for run in row["runs"].split(";"):
                table.setdefault(run, {})[row["item_id"]] = row
    return table


def chrf(bits, split, run):
    path = ROOT / f"outputs/{bits}/{run}_{split}/predictions.jsonl"
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    return CHRF(word_order=2).corpus_score([r["translation"] for r in rows], [[r["reference"] for r in rows]]).score


def mcnemar(a, b, items):
    x = sum(semantic(a[i]) and not semantic(b[i]) for i in items)
    y = sum(semantic(b[i]) and not semantic(a[i]) for i in items)
    n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n)


def evaluate(bits, split):
    table = judgments(bits, split)
    correct = [i for i, row in table["fp_seed42"].items() if not any_error(row)]
    result = {"E": len(correct)}
    for name, runs in RUNS.items():
        share = lambda f: 100 * mean(mean(bool(f(r)) for r in table[run].values()) for run in runs)
        errors = [sum(semantic(table[run][i]) for i in correct) for run in runs]
        result[name] = {"errors": errors, "cser": 100 * mean(errors) / len(correct), "semantic": share(semantic),
                        "polarity": share(lambda r: r["polarity_error"] == "1"),
                        "other": share(lambda r: r["other_meaning_error"] == "1"), "any": share(any_error),
                        "chrf": mean(chrf(bits, split, run) for run in runs),
                        "p_vs_R": [mcnemar(table[run], table["r4_seed42"], correct) for run in runs]}
    return result


def kappa(a, b):
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return (observed - expected) / (1 - expected)


def agreement():
    rows = read(ROOT / "judgments/second_rater_sample.csv")
    part = lambda row, rater: {k[len(rater) + 1:]: v for k, v in row.items() if k.startswith(rater)}
    return {name: kappa(*[[f(part(r, rater)) for r in rows] for rater in ("rater1", "rater2")])
            for name, f in (("polarity or temporal error", semantic), ("any meaning error", any_error))}


if __name__ == "__main__":
    for bits in ("w4", "w3"):
        for split in ("test", "natural"):
            result = evaluate(bits, split)
            print(f"\n{bits[1]}-bit, {'template test set' if split == 'test' else 'natural set'} (|E| = {result.pop('E')})")
            print(f"{'':4}{'CSER':>6} {'errors':>10} {'Sem.':>6} {'Pol.':>6} {'Other':>6} {'Any':>6} {'chrF++':>7}  p against R")
            for name, r in result.items():
                if name == "FP":
                    print(f"{name:4}{'-':>6} {'-':>10} {r['semantic']:6.1f} {r['polarity']:6.1f} {r['other']:6.1f} {r['any']:6.1f} {r['chrf']:7.1f}")
                    continue
                p = "-" if name == "R" else "/".join(f"{x:.3g}" for x in r["p_vs_R"])
                print(f"{name:4}{r['cser']:6.1f} {'/'.join(map(str, r['errors'])):>10} {r['semantic']:6.1f} {r['polarity']:6.1f} "
                      f"{r['other']:6.1f} {r['any']:6.1f} {r['chrf']:7.1f}  {p}")
    print("\nCohen's kappa on the second rater's sample")
    for name, value in agreement().items():
        print(f"  {name}: {value:.2f}")
