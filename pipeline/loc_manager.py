"""Checkpoint manager for the Mongolian meme localization pipeline.

Usage (run from the repo root):
    .venv/bin/python pipeline/loc_manager.py init        # create manifest + worker inputs
    .venv/bin/python pipeline/loc_manager.py claim N     # mark batch N as processing
    .venv/bin/python pipeline/loc_manager.py check N     # validate worker raw output for batch N
    .venv/bin/python pipeline/loc_manager.py finalize N  # validate + merge + mark completed/failed
    .venv/bin/python pipeline/loc_manager.py recover     # re-validate everything, reset stale batches
    .venv/bin/python pipeline/loc_manager.py status      # concise progress summary
    .venv/bin/python pipeline/loc_manager.py pending     # JSON list of batch numbers still to do

Workers write compact localization fields to
    data/processed/localization/raw/batch_NNNN/part_*.jsonl
and this script merges them with the untouched source metadata into
    data/processed/localization/batches/batch_NNNN.jsonl
This script never generates translations.
"""

import json
import sys
from datetime import datetime, timezone

from loc_common import (
    BATCH_DIR, BATCH_SIZE, CYRILLIC_RE, ERRORS_PATH, INPUT_DIR, LATIN_RE,
    LOCALIZATION_MODEL, LOCALIZATION_TYPES, LOC_DIR, MANIFEST_PATH,
    PRECHECK_PATH, PROGRESS_PATH, RAW_DIR, REJECTION_CODES, ROOT,
    SCRIPT_ONLY_CODES, SOURCE_FIELDS, SOURCE_PATH, STYLES, TOPICS, atomic_write_json,
    atomic_write_jsonl, batch_name, jaccard, load_json, load_registry,
    load_source, manifest_lock, norm_caption_text, read_jsonl,
    renderer_ready, word_set,
)

WORKER_FIELDS = [
    "id", "accepted", "reason", "reason_detail", "topic", "style",
    "instruction", "captions_mn", "localization_type", "adaptation_note",
]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------
# Deterministic pre-checks (duplicates, structurally invalid records)
# ------------------------------------------------------------------

def compute_prechecks(records, registry):
    """Return {id: (reason, detail)} for records rejected before translation."""
    rejections = {}
    seen_exact = {}
    kept_by_template = {}

    for r in records:  # records are ordered by popularity (id order)
        rid = r["id"]
        caps = r["captions"]
        tmpl = registry.get(str(r["template_id"]))

        if len(caps) != r["caption_count"] or (
            tmpl and int(tmpl["caption_count"]) != r["caption_count"]
        ):
            rejections[rid] = (
                "caption_count_mismatch",
                f"Record has {len(caps)} captions, caption_count="
                f"{r['caption_count']}, template expects "
                f"{tmpl['caption_count'] if tmpl else 'unknown'}.",
            )
            continue

        if not any(norm_caption_text(c) for c in caps):
            rejections[rid] = ("invalid_caption", "All captions are empty or punctuation only.")
            continue

        key = (str(r["template_id"]), tuple(norm_caption_text(c) for c in caps))
        if key in seen_exact:
            rejections[rid] = (
                "duplicate",
                f"Exact duplicate (normalized captions, same template) of {seen_exact[key]}.",
            )
            continue
        seen_exact[key] = rid

        ws = word_set(caps)
        dup_of = None
        if len(ws) >= 4:
            for other_id, other_ws in kept_by_template.get(key[0], []):
                if jaccard(ws, other_ws) >= 0.9:
                    dup_of = other_id
                    break
        if dup_of:
            rejections[rid] = (
                "near_duplicate",
                f"Near-duplicate (>=90% word overlap, same template) of {dup_of}.",
            )
            continue
        kept_by_template.setdefault(key[0], []).append((rid, ws))

    return rejections


# ------------------------------------------------------------------
# Record validation (shared with validate_localization.py)
# ------------------------------------------------------------------

_EXCEPTIONS = None


def load_exceptions():
    """Manually reviewed per-record exceptions (data/processed/localization/validation_exceptions.json)."""
    global _EXCEPTIONS
    if _EXCEPTIONS is None:
        path = LOC_DIR / "validation_exceptions.json"
        _EXCEPTIONS = load_json(path) if path.exists() else {}
    return _EXCEPTIONS


def validate_worker_record(src, rec):
    """Validate the worker-produced fields of one record. Returns (errors, warnings)."""
    errs, warns = [], []
    rid = src["id"]

    def e(msg):
        errs.append(f"{rid}: {msg}")

    def w(msg):
        warns.append(f"{rid}: {msg}")

    unknown = set(rec) - set(WORKER_FIELDS)
    if unknown:
        e(f"unknown fields {sorted(unknown)}")

    accepted = rec.get("accepted")
    if not isinstance(accepted, bool):
        e("'accepted' must be true or false")
        return errs, warns

    if not accepted:
        reason = rec.get("reason")
        if reason not in REJECTION_CODES:
            e(f"invalid rejection reason {reason!r}")
        elif reason in SCRIPT_ONLY_CODES:
            e(f"reason {reason!r} is assigned by scripts only; accept the record or use another code")
        detail = rec.get("reason_detail")
        if not isinstance(detail, str) or len(detail.strip()) < 10:
            e("rejected records need a specific 'reason_detail' (>= 10 chars)")
        return errs, warns

    if rec.get("reason") is not None:
        e("accepted records must have reason=null")

    if rec.get("topic") not in TOPICS:
        e(f"invalid topic {rec.get('topic')!r}")
    if rec.get("style") not in STYLES:
        e(f"invalid style {rec.get('style')!r}")

    ltype = rec.get("localization_type")
    if ltype not in LOCALIZATION_TYPES:
        e(f"invalid localization_type {ltype!r}")
    note = rec.get("adaptation_note")
    if ltype == "cultural_adaptation" and not (isinstance(note, str) and note.strip()):
        e("cultural_adaptation requires a non-empty 'adaptation_note' explaining the change")

    caps_src = src["captions"]
    caps = rec.get("captions_mn")
    if not isinstance(caps, list) or not all(isinstance(c, str) for c in caps):
        e("'captions_mn' must be a list of strings")
        return errs, warns
    if len(caps) != len(caps_src):
        e(f"caption count {len(caps)} != source {len(caps_src)}")
        return errs, warns

    any_cyr = False
    allow_latin = bool(load_exceptions().get(rid, {}).get("allow_latin_captions"))
    for i, (s, m) in enumerate(zip(caps_src, caps), 1):
        s_empty, m_empty = not s.strip(), not m.strip()
        if s_empty and not m_empty:
            e(f"caption {i} must stay empty (source caption is empty)")
            continue
        if not s_empty and m_empty:
            e(f"caption {i} is empty but source caption is not")
            continue
        if m_empty:
            continue
        if m != m.strip():
            w(f"caption {i} has leading/trailing whitespace")
        if CYRILLIC_RE.search(m):
            any_cyr = True
        elif LATIN_RE.search(m):
            m_words = norm_caption_text(m).split()
            overlap = jaccard(set(m_words), set(norm_caption_text(s).split()))
            if allow_latin:
                w(f"caption {i} Latin-only (allowed by validation_exceptions.json)")
            elif len(m_words) >= 4 or (len(m_words) >= 3 and overlap >= 0.6):
                e(f"caption {i} is English-only (untranslated?)")
            else:
                w(f"caption {i} has no Cyrillic ({m[:40]!r})")
        limit_hard = max(110, int(len(s) * 2.0))
        limit_soft = max(75, int(len(s) * 1.5))
        if len(m) > limit_hard:
            e(f"caption {i} too long ({len(m)} chars, source {len(s)})")
        elif len(m) > limit_soft:
            w(f"caption {i} long ({len(m)} chars, source {len(s)})")
    if not any_cyr and not allow_latin:
        e("no Mongolian Cyrillic in any caption")

    instr = rec.get("instruction")
    if not isinstance(instr, str) or not instr.strip():
        e("missing 'instruction'")
    else:
        if not CYRILLIC_RE.search(instr):
            e("instruction has no Mongolian Cyrillic")
        if not 12 <= len(instr) <= 260:
            e(f"instruction length {len(instr)} outside 12..260")
        if str(src["template_id"]) in instr:
            e("instruction must not mention the template id")
        low = instr.casefold()
        if "template" in low or "загвар" in low:
            w("instruction mentions a template; it should describe the concept only")
        for i, m in enumerate(caps, 1):
            if len(m.strip()) >= 15 and m.strip().casefold() in low:
                e(f"instruction contains caption {i} verbatim (reveals the punchline)")

    return errs, warns


def merge_record(src, rec, registry, batch_id):
    out = {k: src[k] for k in SOURCE_FIELDS}
    accepted = rec["accepted"]
    out["language"] = "mn" if accepted else src["language"]
    out["original_language"] = src["language"]
    out["accepted"] = accepted
    out["reason"] = None if accepted else rec["reason"]
    out["reason_detail"] = None if accepted else rec["reason_detail"]
    for k in ("topic", "style", "instruction", "captions_mn", "localization_type"):
        out[k] = rec.get(k) if accepted else None
    out["adaptation_note"] = (rec.get("adaptation_note") or None) if accepted else None
    out["localization_model"] = LOCALIZATION_MODEL if rec.get("_by") != "script" else None
    tmpl = registry.get(str(src["template_id"]))
    out["renderer_ready"] = bool(accepted and renderer_ready(tmpl, src["caption_count"]))
    out["batch_id"] = batch_id
    return out


# ------------------------------------------------------------------
# Manifest helpers
# ------------------------------------------------------------------

def load_manifest():
    if not MANIFEST_PATH.exists():
        sys.exit("manifest.json missing - run: .venv/bin/python pipeline/loc_manager.py init")
    return load_json(MANIFEST_PATH)


def get_batch(manifest, n):
    for b in manifest["batches"]:
        if b["index"] == int(n):
            return b
    sys.exit(f"unknown batch {n}")


def write_progress(manifest):
    counts = {"pending": 0, "processing": 0, "completed": 0, "failed": 0}
    acc = rej = done_records = 0
    for b in manifest["batches"]:
        counts[b["status"]] += 1
        if b["status"] == "completed":
            acc += b["accepted"] or 0
            rej += b["rejected"] or 0
            done_records += len(b["record_ids"])
    total = manifest["total_records"]
    progress = {
        "updated_at": now(),
        "total_records": total,
        "processed_records": done_records,
        "accepted_records": acc,
        "rejected_records": rej,
        "pending_records": total - done_records,
        "batches_total": len(manifest["batches"]),
        "batches": counts,
    }
    atomic_write_json(PROGRESS_PATH, progress)
    return progress


def append_errors(batch_id, errors):
    LOC_DIR.mkdir(parents=True, exist_ok=True)
    with open(ERRORS_PATH, "a", encoding="utf-8") as f:
        for msg in errors:
            f.write(json.dumps({"time": now(), "batch_id": batch_id, "error": msg},
                               ensure_ascii=False) + "\n")


def raw_records(n):
    """Load all worker part files for batch n."""
    d = RAW_DIR / batch_name(n)
    files = sorted(d.glob("*.jsonl")) if d.exists() else []
    recs, errs = [], []
    for p in files:
        r, e = read_jsonl(p)
        recs.extend(r)
        errs.extend(e)
    return recs, errs, files


# ------------------------------------------------------------------
# Commands
# ------------------------------------------------------------------

def cmd_init(force=False):
    if MANIFEST_PATH.exists() and not force:
        print("manifest exists; not overwriting (use --force to rebuild). Run 'recover' instead.")
        return
    src_by_id, records = load_source()
    registry = load_registry()
    pre = compute_prechecks(records, registry)

    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    BATCH_DIR.mkdir(parents=True, exist_ok=True)

    batches = []
    for start in range(0, len(records), BATCH_SIZE):
        n = start // BATCH_SIZE + 1
        chunk = records[start:start + BATCH_SIZE]
        worker = [r for r in chunk if r["id"] not in pre]
        atomic_write_json(INPUT_DIR / f"{batch_name(n)}.json", [
            {
                "id": r["id"],
                "template_id": r["template_id"],
                "template_name": r["template_name"],
                "caption_count": r["caption_count"],
                "captions": r["captions"],
            }
            for r in worker
        ])
        batches.append({
            "batch_id": batch_name(n),
            "index": n,
            "record_ids": [r["id"] for r in chunk],
            "worker_record_ids": [r["id"] for r in worker],
            "precheck_rejected_ids": [r["id"] for r in chunk if r["id"] in pre],
            "status": "pending",
            "accepted": None,
            "rejected": None,
            "warnings": 0,
            "validation_errors": [],
            "retry_count": 0,
            "output_file": str((BATCH_DIR / f"{batch_name(n)}.jsonl").relative_to(ROOT)),
            "updated_at": now(),
        })

    atomic_write_json(PRECHECK_PATH, {rid: {"reason": r, "reason_detail": d}
                                      for rid, (r, d) in pre.items()})

    # Legacy outputs (qwen3:8b test run) are checked for reuse.
    legacy = ROOT / "data/processed/memes_mn.jsonl"
    legacy_note = {"path": str(legacy.relative_to(ROOT)), "records": 0, "reusable": 0,
                   "reason": None}
    if legacy.exists():
        recs, _ = read_jsonl(legacy)
        legacy_note["records"] = len(recs)
        reusable = 0
        for r in recs:
            if r.get("id") in src_by_id and all(k in r for k in WORKER_FIELDS if k != "id"):
                er, _ = validate_worker_record(src_by_id[r["id"]], {k: r.get(k) for k in WORKER_FIELDS if k != "id"})
                reusable += not er
        legacy_note["reusable"] = reusable
        legacy_note["reason"] = ("Legacy records lack required fields (reason_detail, "
                                 "localization_type, ...) or captions_mn; re-localized.")
    manifest = {
        "version": 1,
        "created_at": now(),
        "source": str(SOURCE_PATH.relative_to(ROOT)),
        "batch_size": BATCH_SIZE,
        "total_records": len(records),
        "precheck_rejections": len(pre),
        "legacy": legacy_note,
        "batches": batches,
    }
    atomic_write_json(MANIFEST_PATH, manifest)
    write_progress(manifest)
    by_reason = {}
    for r, _ in pre.values():
        by_reason[r] = by_reason.get(r, 0) + 1
    print(f"init: {len(batches)} batches, {len(records)} records, "
          f"precheck rejections {by_reason or 0}, legacy reusable {legacy_note['reusable']}/{legacy_note['records']}")


def cmd_claim(n):
    with manifest_lock():
        m = load_manifest()
        b = get_batch(m, n)
        if b["status"] == "completed":
            print(f"{b['batch_id']} already completed - nothing to do")
            return
        b["status"] = "processing"
        b["updated_at"] = now()
        atomic_write_json(MANIFEST_PATH, m)
        write_progress(m)
    print(f"claimed {b['batch_id']}: {len(b['worker_record_ids'])} records")
    print(f"input:  {(INPUT_DIR / (b['batch_id'] + '.json')).relative_to(ROOT)}")
    print(f"output: {(RAW_DIR / b['batch_id']).relative_to(ROOT)}/part_*.jsonl")


def check_batch(n, src_by_id, manifest):
    b = get_batch(manifest, n)
    recs, errs, files = raw_records(n)
    warns = []
    if not files:
        return b, [f"no raw part files in {(RAW_DIR / b['batch_id']).relative_to(ROOT)}"], [], {}
    expected = set(b["worker_record_ids"])
    seen = {}
    for rec in recs:
        rid = rec.get("id")
        if rid not in expected:
            errs.append(f"{rid}: id not assigned to this batch (fabricated or wrong batch)")
            continue
        if rid in seen:
            errs.append(f"{rid}: duplicate line")
            continue
        seen[rid] = rec
        e, w = validate_worker_record(src_by_id[rid], rec)
        errs.extend(e)
        warns.extend(w)
    missing = sorted(expected - set(seen))
    if missing:
        errs.append(f"missing {len(missing)} ids: {', '.join(missing[:15])}{' ...' if len(missing) > 15 else ''}")
    return b, errs, warns, seen


def cmd_check(n, quiet=False):
    src_by_id, _ = load_source()
    m = load_manifest()
    b, errs, warns, seen = check_batch(n, src_by_id, m)
    acc = sum(1 for r in seen.values() if r.get("accepted") is True)
    print(f"{b['batch_id']}: {len(seen)}/{len(b['worker_record_ids'])} records, "
          f"accepted {acc}, rejected {len(seen) - acc}, errors {len(errs)}, warnings {len(warns)}")
    for msg in errs[:60]:
        print("ERROR", msg)
    if not quiet:
        for msg in warns[:40]:
            print("WARN ", msg)
    if seen and (len(seen) - acc) / len(seen) > 0.25:
        print("WARN  rejection rate above 25% - re-check that good memes are not over-filtered")
    return 0 if not errs else 1


def finalize_batch(n, src_by_id, registry):
    """Validate + merge batch n. Caller must hold the manifest lock."""
    m = load_manifest()
    b, errs, warns, seen = check_batch(n, src_by_id, m)
    if errs:
        b["status"] = "failed"
        b["retry_count"] += 1
        b["validation_errors"] = errs[:50]
        b["updated_at"] = now()
        append_errors(b["batch_id"], errs[:200])
        atomic_write_json(MANIFEST_PATH, m)
        write_progress(m)
        return b, errs
    pre = load_json(PRECHECK_PATH)
    merged = []
    for rid in b["record_ids"]:
        if rid in pre:
            rec = {"accepted": False, "reason": pre[rid]["reason"],
                   "reason_detail": pre[rid]["reason_detail"], "_by": "script"}
        else:
            rec = seen[rid]
        merged.append(merge_record(src_by_id[rid], rec, registry, b["batch_id"]))
    atomic_write_jsonl(BATCH_DIR / f"{b['batch_id']}.jsonl", merged)
    b["status"] = "completed"
    b["accepted"] = sum(r["accepted"] for r in merged)
    b["rejected"] = len(merged) - b["accepted"]
    b["warnings"] = len(warns)
    b["validation_errors"] = []
    b["updated_at"] = now()
    atomic_write_json(MANIFEST_PATH, m)
    write_progress(m)
    return b, []


def cmd_finalize(n):
    src_by_id, _ = load_source()
    registry = load_registry()
    with manifest_lock():
        b, errs = finalize_batch(n, src_by_id, registry)
    if errs:
        print(f"{b['batch_id']}: FAILED validation ({len(errs)} errors, retry_count={b['retry_count']})")
        for msg in errs[:40]:
            print("ERROR", msg)
        return 1
    print(f"{b['batch_id']}: completed - accepted {b['accepted']}, rejected {b['rejected']}, warnings {b['warnings']}")
    return 0


def cmd_recover():
    """Re-validate every batch on disk; reset stale/invalid ones so they get retried."""
    from validate_localization import validate_batch_file  # local import avoids cycle

    src_by_id, _ = load_source()
    registry = load_registry()
    summary = {"completed": 0, "finalized_from_raw": 0, "reset_to_pending": 0, "not_completed": 0}
    with manifest_lock():
        m = load_manifest()
        for b in m["batches"]:
            out = ROOT / b["output_file"]
            if not out.exists():
                continue
            errs = validate_batch_file(out, b, src_by_id, registry)
            raw_files = list((RAW_DIR / b["batch_id"]).glob("*.jsonl"))
            if not errs and raw_files and max(f.stat().st_mtime for f in raw_files) > out.stat().st_mtime:
                errs = ["raw worker files are newer than the batch output; re-finalizing"]
            if errs:
                append_errors(b["batch_id"], [f"recover: {x}" for x in errs[:50]])
                out.rename(out.with_suffix(".invalid.jsonl"))
                b["status"] = "pending"
                continue
            recs, _ = read_jsonl(out)
            b["status"] = "completed"
            b["accepted"] = sum(r["accepted"] for r in recs)
            b["rejected"] = len(recs) - b["accepted"]
            summary["completed"] += 1
        atomic_write_json(MANIFEST_PATH, m)

        todo = [b["index"] for b in m["batches"] if b["status"] != "completed"]
        for n in todo:
            if (RAW_DIR / batch_name(n)).exists():
                _, errs = finalize_batch(n, src_by_id, registry)
                summary["finalized_from_raw"] += not errs

        m = load_manifest()
        for b in m["batches"]:
            if b["status"] == "completed":
                continue
            summary["not_completed"] += 1
            if b["status"] == "processing":
                b["status"] = "pending"
                summary["reset_to_pending"] += 1
        atomic_write_json(MANIFEST_PATH, m)
        p = write_progress(m)
    print("recover:", summary, "| progress:", {k: p[k] for k in (
        "processed_records", "accepted_records", "rejected_records", "pending_records")})


def cmd_status():
    m = load_manifest()
    p = write_progress(m)
    todo = [b["index"] for b in m["batches"] if b["status"] != "completed"]
    failed = [b["index"] for b in m["batches"] if b["status"] == "failed"]
    print(json.dumps({k: p[k] for k in p if k != "updated_at"}, ensure_ascii=False))
    print("not completed:", todo if len(todo) <= 40 else f"{todo[:40]} ... ({len(todo)})")
    if failed:
        print("failed:", failed)


def cmd_pending():
    m = load_manifest()
    print(json.dumps([b["index"] for b in m["batches"] if b["status"] != "completed"]))


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "init":
        return cmd_init(force="--force" in rest) or 0
    if cmd == "claim":
        return cmd_claim(rest[0]) or 0
    if cmd == "check":
        return cmd_check(rest[0], quiet="--quiet" in rest)
    if cmd == "finalize":
        return cmd_finalize(rest[0])
    if cmd == "recover":
        return cmd_recover() or 0
    if cmd == "status":
        return cmd_status() or 0
    if cmd == "pending":
        return cmd_pending() or 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
