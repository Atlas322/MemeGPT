"""Validate all localized batch files and write the localization quality report.

Usage:
    .venv/bin/python pipeline/validate_localization.py            # all batches
    .venv/bin/python pipeline/validate_localization.py --strict   # exit 1 on any error

Writes data/processed/localization/quality_report.json.
"""

import json
import statistics
import sys
from collections import Counter

from loc_common import (
    CYRILLIC_RE, MANIFEST_PATH, QUALITY_PATH, REJECTION_CODES, ROOT,
    SOURCE_FIELDS, STYLES, TOPICS, atomic_write_json, load_json,
    load_registry, load_source, norm_caption_text, read_jsonl,
    renderer_ready,
)
from loc_manager import WORKER_FIELDS, validate_worker_record

LOC_FIELDS = [
    "original_language", "accepted", "reason", "reason_detail", "topic",
    "style", "instruction", "captions_mn", "localization_type",
    "adaptation_note", "localization_model", "renderer_ready", "batch_id",
]


def validate_record(rec, src, registry, batch_id):
    """Validate a merged record. Returns (errors, warnings)."""
    errs, warns = [], []
    rid = rec.get("id")
    if src is None:
        return [f"{rid}: not present in source dataset (fabricated?)"], []

    missing = [k for k in SOURCE_FIELDS + LOC_FIELDS if k not in rec]
    if missing:
        errs.append(f"{rid}: missing fields {missing}")
        return errs, warns

    for k in SOURCE_FIELDS:
        if k == "language":
            continue
        if rec[k] != src[k]:
            errs.append(f"{rid}: source field {k!r} was modified")
    if rec["original_language"] != src["language"]:
        errs.append(f"{rid}: original_language != source language")
    expected_lang = "mn" if rec["accepted"] else src["language"]
    if rec["language"] != expected_lang:
        errs.append(f"{rid}: language should be {expected_lang!r}")
    if rec["batch_id"] != batch_id:
        errs.append(f"{rid}: batch_id mismatch")

    tmpl = registry.get(str(src["template_id"]))
    if tmpl is None:
        errs.append(f"{rid}: template {src['template_id']} not in registry")
    elif int(tmpl["caption_count"]) != src["caption_count"] and rec["accepted"]:
        errs.append(f"{rid}: template expects {tmpl['caption_count']} captions")

    if rec["accepted"] is not True and rec["accepted"] is not False:
        errs.append(f"{rid}: accepted must be boolean")
        return errs, warns

    if rec["accepted"]:
        worker = {k: rec.get(k) for k in WORKER_FIELDS}
        e, w = validate_worker_record(src, worker)
        errs.extend(e)
        warns.extend(w)
        if rec["localization_model"] is None:
            errs.append(f"{rid}: accepted record without localization_model")
    else:
        if rec["reason"] not in REJECTION_CODES:
            errs.append(f"{rid}: invalid rejection reason {rec['reason']!r}")
        if not isinstance(rec["reason_detail"], str) or not rec["reason_detail"].strip():
            errs.append(f"{rid}: rejected record without reason_detail")
        if rec["captions_mn"] is not None:
            errs.append(f"{rid}: rejected record should not carry captions_mn")

    ready = bool(rec["accepted"] and renderer_ready(tmpl, src["caption_count"]))
    if rec["renderer_ready"] != ready:
        errs.append(f"{rid}: renderer_ready={rec['renderer_ready']} but registry says {ready}")
    return errs, warns


def validate_batch_file(path, batch, src_by_id, registry, warnings_out=None):
    recs, errs = read_jsonl(path)
    ids = [r.get("id") for r in recs]
    if ids != batch["record_ids"]:
        missing = set(batch["record_ids"]) - set(ids)
        extra = set(ids) - set(batch["record_ids"])
        errs.append(f"{batch['batch_id']}: id list mismatch (missing {len(missing)}, "
                    f"extra {len(extra)}, order_ok={not missing and not extra})")
    for r in recs:
        e, w = validate_record(r, src_by_id.get(r.get("id")), registry, batch["batch_id"])
        errs.extend(e)
        if warnings_out is not None:
            warnings_out.extend(w)
    return errs


def length_stats(values):
    if not values:
        return None
    values = sorted(values)
    return {
        "count": len(values),
        "mean": round(statistics.mean(values), 2),
        "median": statistics.median(values),
        "p95": values[int(0.95 * (len(values) - 1))],
        "max": values[-1],
        "min": values[0],
    }


def main():
    strict = "--strict" in sys.argv
    src_by_id, records = load_source()
    registry = load_registry()
    manifest = load_json(MANIFEST_PATH)

    all_errs, all_warns = [], []
    seen_ids = Counter()
    accepted, rejected = [], []
    status = Counter(b["status"] for b in manifest["batches"])

    for b in manifest["batches"]:
        path = ROOT / b["output_file"]
        if b["status"] != "completed":
            continue
        if not path.exists():
            all_errs.append(f"{b['batch_id']}: marked completed but output file missing")
            continue
        warns = []
        all_errs.extend(validate_batch_file(path, b, src_by_id, registry, warns))
        all_warns.extend(warns)
        recs, _ = read_jsonl(path)
        for r in recs:
            seen_ids[r.get("id")] += 1
            (accepted if r.get("accepted") else rejected).append(r)

    dup_ids = [i for i, c in seen_ids.items() if c > 1]
    for i in dup_ids:
        all_errs.append(f"{i}: appears in {seen_ids[i]} batch files")
    fabricated = [i for i in seen_ids if i not in src_by_id]

    # Duplicate accepted localizations (same template + identical Mongolian captions)
    mn_keys = Counter()
    mn_dups = []
    for r in accepted:
        key = (r["template_id"], tuple(norm_caption_text(c) for c in r["captions_mn"]))
        mn_keys[key] += 1
        if mn_keys[key] == 2:
            mn_dups.append(r["id"])

    processed = len(seen_ids)
    caps_len = [len(c) for r in accepted for c in r["captions_mn"] if c.strip()]
    caps_words = [len(c.split()) for r in accepted for c in r["captions_mn"] if c.strip()]
    instr_len = [len(r["instruction"]) for r in accepted]
    english_only = sum(
        1 for r in accepted for c in r["captions_mn"] if c.strip() and not CYRILLIC_RE.search(c)
    )

    report = {
        "total_source_records": len(records),
        "processed_records": processed,
        "accepted_records": len(accepted),
        "rejected_records": len(rejected),
        "pending_records": len(records) - processed,
        "batch_status": dict(status),
        "failed_batches": [b["batch_id"] for b in manifest["batches"] if b["status"] == "failed"],
        "acceptance_rate": round(len(accepted) / processed, 4) if processed else None,
        "rejection_reasons": dict(Counter(r["reason"] for r in rejected).most_common()),
        "topic_distribution": dict(Counter(r["topic"] for r in accepted).most_common()),
        "style_distribution": dict(Counter(r["style"] for r in accepted).most_common()),
        "localization_type_distribution": dict(Counter(r["localization_type"] for r in accepted).most_common()),
        "template_distribution": dict(Counter(
            f"{r['template_id']} {r['template_name']}" for r in accepted).most_common()),
        "renderer_ready_records": sum(r["renderer_ready"] for r in accepted),
        "renderer_ready_templates": sorted({r["template_id"] for r in accepted if r["renderer_ready"]}),
        "duplicate_ids_across_batches": len(dup_ids),
        "fabricated_ids": len(fabricated),
        "duplicate_accepted_mn_localizations": len(mn_dups),
        "duplicate_accepted_mn_ids": mn_dups[:200],
        "caption_length_chars_mn": length_stats(caps_len),
        "caption_length_words_mn": length_stats(caps_words),
        "instruction_length_chars": length_stats(instr_len),
        "captions_without_cyrillic": english_only,
        "validation_error_count": len(all_errs),
        "validation_errors": all_errs[:300],
        "validation_warning_count": len(all_warns),
        "validation_warning_types": dict(Counter(
            w.split(": ", 1)[1].split(" (")[0] for w in all_warns).most_common(20)),
        "validation_warnings_sample": all_warns[:100],
        "topics_allowed": TOPICS,
        "styles_allowed": STYLES,
    }
    atomic_write_json(QUALITY_PATH, report)
    print(json.dumps({k: report[k] for k in (
        "processed_records", "accepted_records", "rejected_records", "pending_records",
        "acceptance_rate", "validation_error_count", "validation_warning_count",
        "duplicate_accepted_mn_localizations", "renderer_ready_records")}, ensure_ascii=False))
    for e in all_errs[:20]:
        print("ERROR", e)
    return 1 if (strict and all_errs) else 0


if __name__ == "__main__":
    sys.exit(main())
