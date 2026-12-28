"""Build the final Mongolian MemeGPT dataset from validated localization batches.

Usage:
    .venv/bin/python pipeline/build_mn_dataset.py              # requires every batch completed
    .venv/bin/python pipeline/build_mn_dataset.py --allow-partial --dry-run   # testing only

Outputs:
    data/processed/memes_mn.json / memes_mn.jsonl   accepted records (all fields)
    data/processed/rejected.json                    rejected records (all fields + reason)
    data/processed/memes_mn_renderer_ready.jsonl    accepted records whose template is renderer-ready
    data/processed/train.jsonl / val.jsonl / test.jsonl
    data/processed/quality_report.json
    data/train.txt / val.txt / test.txt
Split: deterministic 80/10/10 (seed 42) over leakage groups, balanced per template.
"""

import json
import random
import shutil
import sys
import unicodedata
from collections import Counter, defaultdict

from loc_common import (
    MANIFEST_PATH, QUALITY_PATH, ROOT, atomic_write_json, atomic_write_jsonl,
    atomic_write_text, jaccard, load_json, norm_caption_text, read_jsonl,
    word_set,
)

SEED = 42
SPLITS = {"train": 0.8, "val": 0.1, "test": 0.1}
RELATED_JACCARD = 0.6
PROCESSED = ROOT / "data/processed"


def clean(text):
    text = unicodedata.normalize("NFC", text or "")
    return " ".join(text.split())


def prompt_text(r):
    return f"<BOS>\n<INSTRUCTION> {clean(r['instruction'])}\n"


def completion_text(r):
    lines = [
        f"<TOPIC> {r['topic']}",
        f"<STYLE> {r['style']}",
        f"<TEMPLATE> {r['template_id']}",
    ]
    for i, c in enumerate(r["captions_mn"], 1):
        c = clean(c)
        lines.append(f"<CAPTION_{i}> {c}" if c else f"<CAPTION_{i}>")
    lines.append("<EOS>")
    return "\n".join(lines) + "\n"


class DSU:
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra > rb:
                ra, rb = rb, ra
            self.p[rb] = ra


BOILERPLATE_DF = 0.25  # words in >= 25% of a template's records are template formula, not content


def content_words(captions, boiler):
    return {w for w in word_set(captions) if w not in boiler}


def build_groups(accepted):
    """Group exact/near-duplicate and related records so they share a split.

    Template formula words ("one does not simply", "y'all got any more of") are
    ignored, otherwise every meme of a template would be chained together.
    """
    ids = [r["id"] for r in accepted]
    dsu = DSU(ids)
    by_template = defaultdict(list)
    exact_en = {}
    for r in accepted:
        by_template[r["template_id"]].append(r)
        key = tuple(norm_caption_text(c) for c in r["captions"])
        if key in exact_en:
            dsu.union(r["id"], exact_en[key])
        else:
            exact_en[key] = r["id"]
    for recs in by_template.values():
        boiler = {}
        for field in ("captions", "captions_mn"):
            df = Counter(w for r in recs for w in word_set(r[field]))
            boiler[field] = {w for w, c in df.items() if c >= BOILERPLATE_DF * len(recs)}
        en = [content_words(r["captions"], boiler["captions"]) for r in recs]
        mn = [content_words(r["captions_mn"], boiler["captions_mn"]) for r in recs]
        long_caption = {}
        for r in recs:  # same long content caption within a template
            for c in r["captions"]:
                words = [w for w in norm_caption_text(c).split() if w not in boiler["captions"]]
                if len(words) >= 4:
                    k = " ".join(words)
                    if k in long_caption:
                        dsu.union(r["id"], long_caption[k])
                    else:
                        long_caption[k] = r["id"]
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                if (min(len(en[i]), len(en[j])) >= 2 and jaccard(en[i], en[j]) >= RELATED_JACCARD) or (
                    min(len(mn[i]), len(mn[j])) >= 2 and jaccard(mn[i], mn[j]) >= RELATED_JACCARD
                ):
                    dsu.union(recs[i]["id"], recs[j]["id"])
    groups = defaultdict(list)
    for r in accepted:
        groups[dsu.find(r["id"])].append(r)
    return groups


def assign_splits(groups):
    template_total = Counter()
    for g in groups.values():
        for r in g:
            template_total[r["template_id"]] += 1
    keys = sorted(groups)
    random.Random(SEED).shuffle(keys)
    keys.sort(key=lambda k: -len(groups[k]))  # stable: big groups first, ties in shuffled order
    counts = {s: Counter() for s in SPLITS}
    totals = Counter()
    n_total = sum(template_total.values())
    assignment = {}
    for k in keys:
        g = groups[k]
        tmpl = Counter(r["template_id"] for r in g)

        def score(s):
            t_ratio = sum(
                (counts[s][t] + c) / (SPLITS[s] * template_total[t]) for t, c in tmpl.items()
            ) / len(tmpl)
            o_ratio = (totals[s] + len(g)) / (SPLITS[s] * n_total)
            return (round(o_ratio, 3) > 1.0, t_ratio + o_ratio, list(SPLITS).index(s))

        s = min(SPLITS, key=score)
        assignment[k] = s
        totals[s] += len(g)
        for t, c in tmpl.items():
            counts[s][t] += c
    return assignment


def main():
    allow_partial = "--allow-partial" in sys.argv
    dry_run = "--dry-run" in sys.argv
    manifest = load_json(MANIFEST_PATH)
    not_done = [b["batch_id"] for b in manifest["batches"] if b["status"] != "completed"]
    if not_done and not allow_partial:
        sys.exit(f"{len(not_done)} batches not completed (e.g. {not_done[:5]}); finish localization first")

    loc_report = load_json(QUALITY_PATH) if QUALITY_PATH.exists() else {}
    if loc_report.get("validation_error_count") and not allow_partial:
        sys.exit("validate_localization.py reports errors; fix them before building")

    records = []
    for b in manifest["batches"]:
        if b["status"] == "completed":
            recs, errs = read_jsonl(ROOT / b["output_file"])
            if errs:
                sys.exit(f"malformed batch file {b['output_file']}: {errs[:3]}")
            records.extend(recs)

    accepted, rejected = [], []
    seen_mn = {}
    for r in records:
        if not r["accepted"]:
            rejected.append(r)
            continue
        key = (r["template_id"], tuple(norm_caption_text(c) for c in r["captions_mn"]))
        if key in seen_mn:
            r = dict(r)
            r.update({
                "accepted": False, "reason": "duplicate", "language": r["original_language"],
                "reason_detail": f"Mongolian localization identical to {seen_mn[key]} (same template); "
                                 "removed by post-localization dedup.",
                "dedup_stage": "post_localization", "renderer_ready": False,
            })
            rejected.append(r)
            continue
        seen_mn[key] = r["id"]
        accepted.append(r)

    groups = build_groups(accepted)
    assignment = assign_splits(groups)
    split_of, group_of = {}, {}
    for k, g in groups.items():
        for r in g:
            split_of[r["id"]] = assignment[k]
            group_of[r["id"]] = k

    split_recs = {s: [] for s in SPLITS}
    for r in accepted:
        ex = dict(r)
        ex["split"] = split_of[r["id"]]
        ex["group_id"] = group_of[r["id"]]
        ex["prompt"] = prompt_text(r)
        ex["completion"] = completion_text(r)
        ex["text"] = ex["prompt"] + ex["completion"]
        split_recs[ex["split"]].append(ex)

    # leakage check: no group spans two splits
    group_splits = defaultdict(set)
    for s, recs in split_recs.items():
        for r in recs:
            group_splits[r["group_id"]].add(s)
    leaks = [g for g, ss in group_splits.items() if len(ss) > 1]
    assert not leaks, f"group leakage: {leaks[:5]}"

    renderer_ready = [r for r in accepted if r["renderer_ready"]]
    template_names = {r["template_id"]: r["template_name"] for r in records}
    split_stats = {}
    for s, recs in split_recs.items():
        split_stats[s] = {
            "records": len(recs),
            "templates": len({r["template_id"] for r in recs}),
            "topics": dict(Counter(r["topic"] for r in recs).most_common()),
            "renderer_ready": sum(r["renderer_ready"] for r in recs),
        }
    template_split = {
        f"{t} {template_names[t]}": {s: sum(1 for r in split_recs[s] if r["template_id"] == t) for s in SPLITS}
        for t in sorted({r["template_id"] for r in accepted}, key=lambda t: template_names[t])
    }
    group_sizes = Counter(len(g) for g in groups.values())

    report = dict(loc_report)
    report.update({
        "dataset_build": {
            "seed": SEED,
            "split_ratios": SPLITS,
            "accepted_after_post_dedup": len(accepted),
            "post_localization_duplicates_removed": sum(
                1 for r in rejected if r.get("dedup_stage") == "post_localization"),
            "rejected_total": len(rejected),
            "rejection_reasons_final": dict(Counter(r["reason"] for r in rejected).most_common()),
            "leakage_groups": len(groups),
            "multi_record_groups": sum(1 for g in groups.values() if len(g) > 1),
            "records_in_multi_record_groups": sum(len(g) for g in groups.values() if len(g) > 1),
            "largest_group": max(group_sizes) if group_sizes else 0,
            "splits": split_stats,
            "template_split_counts": template_split,
            "renderer_ready_subset": len(renderer_ready),
            "partial_build": bool(not_done),
        },
        "localization_review": (load_json(ROOT / "data/processed/localization/review/review_results.json")
                                if (ROOT / "data/processed/localization/review/review_results.json").exists() else None),
        "license_note": "Source records come from imgflip; license is unknown (null) for every record. "
                        "This dataset is NOT cleared for redistribution.",
    })

    if dry_run:
        print(json.dumps(report["dataset_build"]["splits"], ensure_ascii=False))
        print("dry run: nothing written")
        return 0

    legacy = ROOT / "data/legacy"
    legacy.mkdir(exist_ok=True)
    for name in ("train.txt", "val.txt", "test.txt"):
        src, dst = ROOT / "data" / name, legacy / f"{name[:-4]}_v0.txt"
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    atomic_write_json(PROCESSED / "memes_mn.json", accepted)
    atomic_write_jsonl(PROCESSED / "memes_mn.jsonl", accepted)
    atomic_write_json(PROCESSED / "rejected.json", rejected)
    atomic_write_jsonl(PROCESSED / "memes_mn_renderer_ready.jsonl", renderer_ready)
    for s, recs in split_recs.items():
        atomic_write_jsonl(PROCESSED / f"{s}.jsonl", recs)
        atomic_write_text(ROOT / "data" / f"{s}.txt", "\n".join(r["text"] for r in recs))
    atomic_write_json(PROCESSED / "quality_report.json", report)

    print(json.dumps({
        "accepted": len(accepted), "rejected": len(rejected),
        "train": len(split_recs["train"]), "val": len(split_recs["val"]), "test": len(split_recs["test"]),
        "renderer_ready": len(renderer_ready), "groups": len(groups),
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
