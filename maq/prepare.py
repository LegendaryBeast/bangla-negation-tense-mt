"""Audit the original CSV, freeze family splits, and export a human review queue."""
import argparse
import collections
import csv
import random
import re
import unicodedata
from pathlib import Path
from .common import digest, file_hash, read_csv, read_json, write_csv, write_json, write_jsonl

TEXT_FIELDS = ["x", "y", "x_alt", "y_alt"]
REVIEW_FIELDS = [
    "contrast_id", "family_id", "split", "group", "source_rows", "labels",
    *TEXT_FIELDS, "flags", "status", "reviewer", "notes"
]
# These are candidate substitutions, not validated translations.
# Review grammar, agreement, Bangla case endings and semantic alignment after substitution.
SLOTS = {
    "name": ("Rina", "রিনা"), "name1": ("Rina", "রিনা"),
    "name2": ("Karim", "করিম"), "name_f": ("Rina", "রিনা"),
    "name_m": ("Karim", "করিম"), "he/she": ("she", "সে"),
    "his/her": ("her", "তার"), "him/her": ("her", "তাকে"),
    "food": ("rice", "ভাত"), "food/fruit/fish": ("rice", "ভাত"),
    "fruit": ("mangoes", "আম"), "fish": ("fish", "মাছ"),
    "country": ("Bangladesh", "বাংলাদেশ"), "country1": ("Bangladesh", "বাংলাদেশ"),
    "country2": ("India", "ভারত"), "country/city": ("Dhaka", "ঢাকা"),
    "city": ("Dhaka", "ঢাকা"), "city1": ("Dhaka", "ঢাকা"),
    "city2": ("Sylhet", "সিলেট"), "place": ("school", "স্কুল"),
    "place/country/city": ("Dhaka", "ঢাকা"), "relation": ("brother", "ভাই"),
    "sport": ("football", "ফুটবল"), "tree": ("mango tree", "আমগাছ"),
    "flower": ("roses", "গোলাপ"), "color": ("red", "লাল"),
    "animal": ("cat", "বিড়াল"), "bird": ("sparrow", "চড়ুই"),
    "vehicle": ("bus", "বাস"), "job": ("teacher", "শিক্ষক"),
    "toy": ("doll", "পুতুল"), "cloth": ("shirt", "জামা"),
    "furniture": ("chair", "চেয়ার"), "stationary": ("pen", "কলম"),
}
# Screening hints only. Text is NFC-normalized so both encodings of the Bangla ya-nukta match.
NEGATION_BN = "(?:\u09a8\u09be|\u09a8\u09bf|\u09a8\u09c7\u0987|\u09a8\u09be\u0987|\u09a8\u09af\u09bc|\u09a8\u09a8|\u09a8\u0987|\u09a8\u0993|\u09a8\u09b9\u09c7)"
EN_NEGATION = re.compile(r"\b(not|never|no|none|cannot|nobody|nothing|neither|nor)\b|n't", re.I)
# A standalone particle, or a verb with the attached -ni suffix. Names such as Rina end
# in the na syllable in Bangla, so an attached na is not counted as negation.
BN_NEGATION = re.compile(r"(?:(?:^|\s)" + NEGATION_BN + r"|\S\u09a8\u09bf)(?=[\s\u0964,?!.]|$)")
BN_FINAL_NEGATION = re.compile(r"\s" + NEGATION_BN + r"\s*[\u0964.?!]?\s*$")
LATIN_PHRASE = re.compile(r"[A-Za-z]+(?:\s+[A-Za-z]+){2,}")


def nfc(text):
    return unicodedata.normalize("NFC", text)


def normalize_label(label):
    label = re.sub(r"[_\.]+", " ", label.lower()).strip()
    words = label.split()
    time = next((w for w in ("present", "past", "future") if w in words), None)
    if not time:
        raise ValueError(f"Unrecognized tense label: {label!r}")
    perfect = any(w.startswith("perf") for w in words)
    continuous = any(w.startswith("cont") for w in words)
    aspect = "perfect_continuous" if perfect and continuous else (
        "perfect" if perfect else "continuous" if continuous else "simple")
    return f"{time}_{aspect}"


def instantiate(text, language):
    index = 0 if language == "en" else 1
    def replace(match):
        slot = SLOTS.get(match.group(1).strip().lower())
        return slot[index] if slot else match.group(0)
    return re.sub(r"<([^<>]+)>", replace, text)


def audit_and_families(raw_path):
    with Path(raw_path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    if rows[0][:4] != ["positive_en", "positive_bn", "negative_en", "negative_bn"]:
        raise ValueError("The first four columns do not match the expected dataset.")
    families, current, skipped = [], [], collections.Counter()
    for row_number, row in enumerate(rows[1:], 2):
        if not any(value.strip() for value in row):
            skipped["empty"] += 1
            continue
        if len(row) < 5 or not all(value.strip() for value in row[:4]):
            skipped["metadata_or_incomplete"] += 1
            continue
        label = normalize_label(row[4])
        if label == "present_simple" and current:
            families.append(current)
            current = []
        current.append({
            "row_number": row_number, "label": label,
            "positive_en": row[0].strip(), "positive_bn": row[1].strip(),
            "negative_en": row[2].strip(), "negative_bn": row[3].strip()
        })
    if current:
        families.append(current)
    expected = {f"{t}_{a}" for t in ["present", "past", "future"]
                for a in ["simple", "continuous", "perfect", "perfect_continuous"]}
    for i, family in enumerate(families):
        if len(family) != 12 or {r["label"] for r in family} != expected:
            raise ValueError(f"Family {i} is incomplete/ambiguous. Supply a corrected CSV.")
    report = {
        "sha256": file_hash(raw_path), "data_records": len(rows)-1,
        "complete_rows": sum(map(len, families)), "families": len(families),
        "parallel_templates": 2*sum(map(len, families)), "skipped": dict(skipped),
        "family_rule": "Each present-simple anchor starts a 12-row group; validated labels.",
        "limitation": "Groups are structural candidates, not proven independent event families."
    }
    return families, report


def make_candidates(family, family_id, split):
    by_label = {row["label"]: row for row in family}
    candidates = []
    for row in family:
        candidates.append(("polarity", row, row,
                           row["positive_en"], row["positive_bn"],
                           row["negative_en"], row["negative_bn"]))
    # Deliberately restrict the first pilot to clearly reviewable simple time changes.
    for first, second in [("present_simple", "past_simple"),
                          ("past_simple", "future_simple"),
                          ("present_simple", "future_simple")]:
        a, b = by_label[first], by_label[second]
        candidates.append(("time", a, b, a["positive_en"], a["positive_bn"],
                           b["positive_en"], b["positive_bn"]))
    for group, a, b, x, y, xa, ya in candidates:
        texts = [instantiate(t, lang) for t, lang in zip([x,y,xa,ya], ["en","bn","en","bn"])]
        flags = []
        if any(re.search(r"<[^<>]+>", t) for t in texts):
            flags.append("unresolved_placeholder")
        if re.search(r"\bbeen being\b|\bwas nets\b", x+" "+xa, re.I):
            flags.append("suspect_grammar")
        if group == "polarity" and (re.search(r"\bnot\b|\bnever\b", x, re.I)
                                    or BN_FINAL_NEGATION.search(nfc(texts[1]))):
            flags.append("positive_field_contains_negation")
        if group == "polarity" and (not EN_NEGATION.search(texts[2])
                                    or not BN_NEGATION.search(nfc(texts[3]))):
            flags.append("alternative_lacks_negation")
        if LATIN_PHRASE.search(texts[1]) or LATIN_PHRASE.search(texts[3]):
            flags.append("non_bangla_target")
        if texts[0] == texts[2] or texts[1] == texts[3]:
            flags.append("identical_side")
        yield dict(zip(REVIEW_FIELDS, [
            digest(family_id, group, a["row_number"], b["row_number"]),
            family_id, split, group, f'{a["row_number"]};{b["row_number"]}',
            a["label"]+";"+b["label"], *texts, ";".join(flags), "pending", "", ""
        ]))


def draft(raw, out, config, family_map=None):
    out = Path(out)
    families, audit = audit_and_families(raw)
    # Group exact duplicate anchors together before random splitting.
    anchors = collections.defaultdict(list)
    for family in families:
        anchors[digest(family[0]["positive_en"], family[0]["positive_bn"])].append(family)
    assignments = {key:key for key in anchors}
    if family_map:
        mapping_rows = read_csv(family_map)
        if len(mapping_rows)!=len(anchors) or {r["anchor_id"] for r in mapping_rows}!=set(anchors):
            raise ValueError("The family map must contain each anchor exactly once.")
        assignments = {r["anchor_id"]:r["event_family_id"].strip() for r in mapping_rows}
        if len(assignments)!=len(mapping_rows) or any(not v for v in assignments.values()):
            raise ValueError("Duplicate anchors or empty event family IDs.")
    write_csv(out/"family_map.csv",[
        {"anchor_id":key,"event_family_id":assignments[key],
         "source_row":anchors[key][0][0]["row_number"],
         "anchor_en":anchors[key][0][0]["positive_en"],
         "anchor_bn":anchors[key][0][0]["positive_bn"]} for key in sorted(anchors)],
        ["anchor_id","event_family_id","source_row","anchor_en","anchor_bn"])
    keys = sorted(set(assignments.values()))
    rng = random.Random(config["split_seed"])
    rng.shuffle(keys)
    n_train = int(len(keys)*config["train_fraction"])
    n_dev = int(len(keys)*config["dev_fraction"])
    split_map = {k: ("train" if i<n_train else "dev" if i<n_train+n_dev else "test")
                 for i,k in enumerate(keys)}
    records = []
    for key in sorted(anchors):
        for family in anchors[key]:
            event_family = assignments[key]
            records.extend(make_candidates(family,event_family,split_map[event_family]))
    write_csv(out/"all_candidates.csv", records, REVIEW_FIELDS)
    review = []
    for split in ["train","dev","test"]:
        per_group = (config["target_contrasts"][split]//len(config["groups"])
                     *config["review_multiplier"])
        for group in config["groups"]:
            pool = [r for r in records if r["split"]==split and r["group"]==group]
            rng.shuffle(pool)
            pool.sort(key=lambda r: bool(r["flags"]))
            # Favor coverage of different families, then fill remaining slots.
            selected, seen = [], set()
            for r in pool:
                if r["family_id"] not in seen:
                    selected.append(r); seen.add(r["family_id"])
            ids = {r["contrast_id"] for r in selected}
            selected += [r for r in pool if r["contrast_id"] not in ids]
            review.extend(selected[:per_group])
    write_csv(out/"review_queue.csv", review, REVIEW_FIELDS)
    write_json(out/"family_splits.json", split_map)
    write_json(out/"audit.json", audit)
    write_json(out/"draft_config.json", config)
    write_csv(out/"natural_review.csv", [], [
        "item_id","family_id","source","reference","group","status","reviewer","notes"])
    print(f"Drafted {len(review)} review candidates. All are pending; none are gold.")
    print(f"Audit: {audit['complete_rows']} complete rows in {audit['families']} groups.")


def finalize(review_path, out, config):
    out = Path(out)
    frozen = read_json(out/"family_splits.json")
    rows = read_csv(review_path)
    original = {r["contrast_id"]:r for r in read_csv(out/"all_candidates.csv")}
    ids = [r["contrast_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate contrast IDs in review file.")
    kept = []
    for row in rows:
        if row["status"].strip().lower() != "keep":
            continue
        if row["contrast_id"] not in original:
            raise ValueError("Unknown contrast ID. Add new natural material separately.")
        before = original[row["contrast_id"]]
        for key in ["family_id","split","group","source_rows","labels"]:
            if row[key] != before[key]:
                raise ValueError(f"Frozen provenance changed: {row['contrast_id']} {key}")
        if frozen.get(row["family_id"]) != row["split"]:
            raise ValueError("Family assignment changed after splitting.")
        if not row["reviewer"].strip():
            raise ValueError("Every kept contrast needs a reviewer identifier.")
        if any(not row[k].strip() or re.search(r"<[^<>]+>", row[k]) for k in TEXT_FIELDS):
            raise ValueError(f"Empty text or unresolved placeholder: {row['contrast_id']}")
        if row["x"]==row["x_alt"] or row["y"]==row["y_alt"]:
            raise ValueError("Kept contrasts must differ on both sides.")
        kept.append(row)
    selected = []
    for split in ["train","dev","test"]:
        n = config["target_contrasts"][split]//len(config["groups"])
        if n*len(config["groups"]) != config["target_contrasts"][split]:
            raise ValueError("Target counts must be divisible by number of groups.")
        for group in config["groups"]:
            pool = sorted([r for r in kept if r["split"]==split and r["group"]==group],
                          key=lambda r:r["contrast_id"])
            if len(pool)<n:
                raise ValueError(f"{split}/{group}: need {n} kept contrasts, found {len(pool)}.")
            # A training-pool edit must not change the chosen dev/test subset.
            random.Random(digest(config["split_seed"],split,group)).shuffle(pool)
            selected += pool[:n]
    # Detect exact sentence leakage even across different anchor groups.
    source_splits = collections.defaultdict(set)
    target_splits = collections.defaultdict(set)
    for r in selected:
        for field in ["x","x_alt"]:
            source_splits[r[field].strip()].add(r["split"])
        for field in ["y","y_alt"]:
            target_splits[r[field].strip()].add(r["split"])
    collisions = [s for s,v in source_splits.items() if len(v)>1]
    target_collisions = [s for s,v in target_splits.items() if len(v)>1]
    if collisions or target_collisions:
        write_json(out/"leakage_collisions.json",
                   {"sources":collisions,"targets":target_collisions})
        raise ValueError("Exact text crosses splits. Drop colliding contrasts and rerun.")
    # Broad train/dev/test pools are fixed before teacher filtering or calibration.
    for split in ["train","dev","test"]:
        part = [r for r in selected if r["split"]==split]
        write_jsonl(out/f"{split}.jsonl", part)
        items = {}
        for r in part:
            for x,y in [(r["x"],r["y"]),(r["x_alt"],r["y_alt"])]:
                key = digest(r["family_id"],x,y)
                if key not in items:
                    items[key] = {"item_id":key, "family_id":r["family_id"],
                                  "source":x,"reference":y,"groups":[]}
                if r["group"] not in items[key]["groups"]:
                    items[key]["groups"].append(r["group"])
        write_jsonl(out/f"{split}_items.jsonl", sorted(items.values(),key=lambda r:r["item_id"]))
    write_json(out/"approved_manifest.json", {
        "review_sha256":file_hash(review_path), "config":config,
        "counts":dict(collections.Counter(r["split"] for r in selected)),
        "family_counts":{s:len({r["family_id"] for r in selected if r["split"]==s})
                         for s in ["train","dev","test"]},
        "human_review_required":True, "exact_source_and_target_leakage_checked":True,
        "frozen_sha256":{name:file_hash(out/name) for name in
                          [f"{s}{suffix}.jsonl" for s in ["train","dev","test"]
                           for suffix in ["","_items"]]}
    })
    print("Approved splits written. Training scripts will use only the train split.")


def finalize_natural(review_path, out):
    out = Path(out)
    existing = [r for s in ["train","dev","test"] for r in read_jsonl_local(out/f"{s}_items.jsonl")]
    known_sources = {r["source"] for r in existing}
    known_targets = {r["reference"] for r in existing}
    result, ids = [], set()
    for r in read_csv(review_path):
        if r["status"].strip().lower() != "keep":
            continue
        if not all(r[k].strip() for k in ["item_id","family_id","source","reference","reviewer"]):
            raise ValueError("Natural items need IDs, family IDs, text, and reviewer.")
        if r["item_id"] in ids or r["source"] in known_sources or r["reference"] in known_targets:
            raise ValueError("Natural material duplicates another item/split.")
        if r["family_id"] in {x["family_id"] for x in existing}:
            raise ValueError("Use a new event-family ID for independent natural material.")
        if re.search(r"<[^<>]+>",r["source"]+r["reference"]):
            raise ValueError("Unresolved natural placeholder.")
        ids.add(r["item_id"]); known_sources.add(r["source"]); known_targets.add(r["reference"])
        result.append({"item_id":r["item_id"],"family_id":r["family_id"],
                       "source":r["source"],"reference":r["reference"],
                       "groups":[g.strip() for g in r["group"].split(";") if g.strip()] or ["natural"]})
    if not result:
        raise ValueError("No approved independent natural items.")
    write_jsonl(out/"natural_items.jsonl",result)
    print(f"Wrote {len(result)} independent natural items.")


def read_jsonl_local(path):
    from .common import read_jsonl
    return read_jsonl(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["draft","finalize","natural"])
    parser.add_argument("--raw", default="data/raw/sentence_rules.csv")
    parser.add_argument("--review", default="data/prepared/review_queue.csv")
    parser.add_argument("--out", default="data/prepared")
    parser.add_argument("--config", default="configs/pilot.json")
    parser.add_argument("--family-map",help="CSV mapping anchors to reviewed event-family IDs.")
    args = parser.parse_args()
    config = read_json(args.config)
    if args.action=="draft":
        draft(args.raw,args.out,config,args.family_map)
    elif args.action=="finalize":
        finalize(args.review,args.out,config)
    else:
        finalize_natural(args.review,args.out)


if __name__=="__main__":
    main()
