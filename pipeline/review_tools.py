"""Support for independent localization review.

    .venv/bin/python pipeline/review_tools.py sample [--per-template 6] [--rejected 120] [--shards 4]
        Stratified sample (templates x topics) of accepted records + rejected records,
        written to data/processed/localization/review/sample_K.json.

    .venv/bin/python pipeline/review_tools.py apply
        Applies reviewer fixes from review/fixes_*.jsonl (worker-field format, one per line)
        to the raw worker files, re-finalizes the affected batches, and writes review/summary.json.
"""

import json
import random
import subprocess
import sys
from collections import Counter, defaultdict

from loc_common import (
    LOC_DIR, MANIFEST_PATH, RAW_DIR, ROOT, atomic_write_json, atomic_write_jsonl,
    load_json, read_jsonl,
)
from loc_manager import WORKER_FIELDS

REVIEW_DIR = LOC_DIR / "review"


def all_records():
    m = load_json(MANIFEST_PATH)
    out = []
    for b in m["batches"]:
        if b["status"] == "completed":
            out.extend(read_jsonl(ROOT / b["output_file"])[0])
    return out


def cmd_sample(per_template=6, n_rejected=120, shards=4):
    rng = random.Random(42)
    recs = all_records()
    acc = [r for r in recs if r["accepted"]]
    rej = [r for r in recs if not r["accepted"] and r["reason"] not in ("duplicate", "near_duplicate")]
    by_t = defaultdict(list)
    for r in acc:
        by_t[r["template_id"]].append(r)
    picked = []
    for t, rs in sorted(by_t.items()):
        rng.shuffle(rs)
        topics_seen = set()
        for r in sorted(rs, key=lambda r: r["topic"] in topics_seen):  # prefer new topics
            if len([p for p in picked if p["template_id"] == t]) >= per_template:
                break
            if r["topic"] not in topics_seen or len(topics_seen) >= 4:
                picked.append(r)
                topics_seen.add(r["topic"])
    rng.shuffle(rej)
    picked_rej = rej[:n_rejected]
    sample = picked + picked_rej
    rng.shuffle(sample)
    keep = ["id", "batch_id", "template_id", "template_name", "captions", "accepted", "reason",
            "reason_detail", "topic", "style", "instruction", "captions_mn", "localization_type",
            "adaptation_note"]
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for k in range(shards):
        atomic_write_json(REVIEW_DIR / f"sample_{k + 1}.json",
                          [{f: r[f] for f in keep} for r in sample[k::shards]])
    print(json.dumps({"accepted_sampled": len(picked), "rejected_sampled": len(picked_rej),
                      "templates": len(by_t), "topics": dict(Counter(r["topic"] for r in picked)),
                      "shards": shards}))


def cmd_audit_export(shards=25):
    """Write every accepted record (compact JSONL) into instruction-audit shards."""
    acc = [r for r in all_records() if r["accepted"]]
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    keep = ["id", "template_name", "captions", "captions_mn", "instruction"]
    size = -(-len(acc) // shards)
    for k in range(shards):
        atomic_write_jsonl(REVIEW_DIR / f"audit_{k + 1:02d}.jsonl",
                           [{f: r[f] for f in keep} for r in acc[k * size:(k + 1) * size]])
    print(json.dumps({"accepted": len(acc), "shards": shards, "per_shard": size}))


PATCH_FIELDS = {"instruction", "captions_mn"}


def cmd_apply():
    fixes = {}
    for p in sorted(REVIEW_DIR.glob("fixes_*.jsonl")):
        recs, errs = read_jsonl(p)
        if errs:
            print("ERROR", errs[:5])
        for r in recs:
            fixes[r["id"]] = {k: r.get(k) for k in WORKER_FIELDS}
    patches = {}
    for p in sorted(REVIEW_DIR.glob("patch_*.jsonl")):
        recs, errs = read_jsonl(p)
        if errs:
            print("ERROR", errs[:5])
        for r in recs:
            bad = set(r) - PATCH_FIELDS - {"id", "issue"}
            if bad:
                print("ERROR", p.name, r.get("id"), "unexpected patch fields", sorted(bad))
                continue
            patches.setdefault(r["id"], {}).update({k: v for k, v in r.items() if k in PATCH_FIELDS})
    m = load_json(MANIFEST_PATH)
    batch_of = {rid: b["index"] for b in m["batches"] for rid in b["record_ids"]}
    touched = defaultdict(int)
    patched = 0
    for n in sorted({batch_of[i] for i in list(fixes) + list(patches) if i in batch_of}):
        for part in sorted((RAW_DIR / f"batch_{n:04d}").glob("*.jsonl")):
            recs, _ = read_jsonl(part)
            changed = False
            for i, r in enumerate(recs):
                new = fixes.get(r["id"], r)
                if r["id"] in patches and new.get("accepted"):
                    new = dict(new, **patches[r["id"]])
                    patched += 1
                if new != r:
                    recs[i] = new
                    changed = True
                    touched[n] += 1
            if changed:
                atomic_write_jsonl(part, recs)
    failed = []
    for n in sorted(touched):
        res = subprocess.run([sys.executable, str(ROOT / "pipeline/loc_manager.py"), "finalize", str(n)],
                             capture_output=True, text=True)
        if res.returncode:
            failed.append((n, res.stdout[-800:]))
    summary = {"fixes_requested": len(fixes), "patches_requested": len(patches), "patches_applied": patched, "records_updated": sum(touched.values()),
               "batches_refinalized": len(touched), "refinalize_failures": failed}
    atomic_write_json(REVIEW_DIR / "apply_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False)[:2000])
    return 1 if failed else 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "sample":
        get = lambda f, d: int(a[a.index(f) + 1]) if f in a else d
        cmd_sample(get("--per-template", 6), get("--rejected", 120), get("--shards", 4))
    elif a and a[0] == "audit-export":
        cmd_audit_export(int(a[a.index("--shards") + 1]) if "--shards" in a else 25)
    elif a and a[0] == "apply":
        sys.exit(cmd_apply())
    else:
        print(__doc__)
