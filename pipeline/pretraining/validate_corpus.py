"""Validate the final corpus splits. Exit code 1 on any CRITICAL error.

Checks
  schema           required fields/types, language == "mn", non-empty text
  ids              unique document IDs across all splits
  unicode          NFC-normalized, no U+FFFD, no control characters
  exact dups       recomputed content_hash matches; no hash in two documents
  groups/clusters  every group_id / cluster_id lives in exactly one split
  near dups        fresh MinHash/LSH check: no val/test doc with Jaccard >= 0.8
                   to a train doc (independent of the dedup stage)
  counts           JSONL counts == split report; TXT has one separator per
                   document and identical texts in identical order
  provenance       source configured AND 'approved' in source_catalog.json,
                   license present, source_url or source_document_id present
  tokens           ref_tokens recomputed with the reference tokenizer
  leakage          no held-out MemeGPT caption/instruction contained
  reproducibility  split assignment recomputed from the dedup output matches
"""

from __future__ import annotations

import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402
from deduplicate import LeakageIndex, MinHasher, shingles  # noqa: E402
from split_corpus import DOC_SEPARATOR, SPLITS, assign_splits, group_table  # noqa: E402

REQUIRED = {"id": str, "text": str, "language": str, "source": str, "license": str, "domain": str,
            "content_type": str, "character_count": int, "word_count": int, "ref_tokens": int,
            "content_hash": str, "group_id": str, "cluster_id": str, "split": str}
CONTROL = {chr(c) for c in list(range(0, 9)) + [11, 12] + list(range(14, 32)) + [127]}


def run() -> int:
    conf = C.load_config()
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, str] = {}

    def err(check, msg):
        errors.append(f"[{check}] {msg}")

    catalog = C.load_json(C.REPORTS_DIR / "source_catalog.json", {"sources": []})
    approved = {s["source_key"] for s in catalog["sources"]
                if s.get("source_key") and s["classification"] == "approved"}
    split_report = C.load_json(C.REPORTS_DIR / "split_report.json")
    if split_report is None:
        print("CRITICAL: split_report.json missing")
        return 1

    ids, hashes = set(), {}
    group_split, cluster_split = defaultdict(set), defaultdict(set)
    counts = Counter()
    token_mismatch = 0
    held = LeakageIndex(C.MEME_HELDOUT_PATHS, conf["leakage"]["min_caption_chars"],
                        conf["leakage"]["min_caption_words"])
    leaks = 0
    hasher = MinHasher(conf["dedup"]["num_perm"], conf["seed"])
    sig_rows: dict[str, list] = {s: [] for s in SPLITS}

    for split in SPLITS:
        jpath, tpath = C.SPLITS_DIR / f"{split}.jsonl", C.SPLITS_DIR / f"{split}.txt"
        if not jpath.exists() or not tpath.exists():
            err("files", f"missing {jpath.name} or {tpath.name}")
            continue
        docs = list(C.iter_jsonl(jpath))
        # ---- TXT export consistency
        txt = tpath.read_text(encoding="utf-8")
        chunks = txt.split("\n" + DOC_SEPARATOR + "\n")
        if chunks and chunks[-1] == "":
            chunks = chunks[:-1]
        if len(chunks) != len(docs):
            err("txt_export", f"{split}.txt has {len(chunks)} documents, {split}.jsonl has {len(docs)}")
        elif any(c != d["text"] for c, d in zip(chunks, docs)):
            err("txt_export", f"{split}.txt texts differ from {split}.jsonl")
        texts = [d["text"] for d in docs]
        recount = C.count_ref_tokens(texts)
        for d, t in zip(docs, recount):
            counts[split] += 1
            for k, typ in REQUIRED.items():
                if not isinstance(d.get(k), typ):
                    err("schema", f"{d.get('id')}: field '{k}' missing or not {typ.__name__}")
            if not d.get("text", "").strip():
                err("schema", f"{d['id']}: empty text")
                continue
            if d["language"] != "mn":
                err("schema", f"{d['id']}: language={d['language']}")
            if d["split"] != split:
                err("schema", f"{d['id']}: split field {d['split']} in {split}.jsonl")
            if d["id"] in ids:
                err("ids", f"duplicate id {d['id']}")
            ids.add(d["id"])
            text = d["text"]
            if unicodedata.normalize("NFC", text) != text:
                err("unicode", f"{d['id']}: not NFC")
            if "�" in text or any(ch in CONTROL for ch in text):
                err("unicode", f"{d['id']}: replacement/control characters")
            h = C.content_hash(text)
            if h != d["content_hash"]:
                err("exact_dups", f"{d['id']}: stored content_hash is stale")
            if h in hashes:
                err("exact_dups", f"{d['id']} duplicates {hashes[h]} (exact normalized text)")
            hashes[h] = d["id"]
            group_split[d["group_id"]].add(split)
            cluster_split[d["cluster_id"]].add(split)
            if d["source"] not in conf["sources"]:
                err("provenance", f"{d['id']}: source {d['source']} not configured")
            if d["source"] not in approved:
                err("provenance", f"{d['id']}: source {d['source']} not approved in catalog")
            if not d.get("license"):
                err("provenance", f"{d['id']}: missing license")
            if not (d.get("source_url") or d.get("source_document_id")):
                err("provenance", f"{d['id']}: no source_url/source_document_id")
            if t != d["ref_tokens"]:
                token_mismatch += 1
            if held.check(text):
                leaks += 1
                err("leakage", f"{d['id']}: contains held-out meme text")
            if d["word_count"] >= conf["dedup"]["min_words_for_minhash"]:
                sig_rows[split].append((d["id"], hasher.signature(shingles(text, conf["dedup"]["shingle_words"]))))
    if token_mismatch:
        err("tokens", f"{token_mismatch} documents have stale ref_tokens")
    for s in SPLITS:
        exp = split_report["splits"].get(s, {}).get("docs", 0)
        if counts[s] != exp:
            err("counts", f"{s}: {counts[s]} docs but split_report says {exp}")
        if counts[s] == 0:
            err("counts", f"{s} split is empty")
    crossing = [g for g, ss in group_split.items() if len(ss) > 1]
    if crossing:
        err("groups", f"{len(crossing)} group_ids span several splits, e.g. {crossing[:3]}")
    crossing_c = [g for g, ss in cluster_split.items() if len(ss) > 1]
    if crossing_c:
        err("groups", f"{len(crossing_c)} cluster_ids span several splits")

    # ---- independent cross-split near-duplicate check (LSH, train vs val/test)
    b, r = conf["dedup"]["bands"], conf["dedup"]["rows"]
    cross_near = 0
    if sig_rows["train"]:
        T = np.vstack([s for _, s in sig_rows["train"]])
        buckets = [defaultdict(list) for _ in range(b)]
        for row in range(T.shape[0]):
            for band in range(b):
                buckets[band][T[row, band * r:(band + 1) * r].tobytes()].append(row)
        for s in ("val", "test"):
            for did, sig in sig_rows[s]:
                cands = set()
                for band in range(b):
                    cands.update(buckets[band].get(sig[band * r:(band + 1) * r].tobytes(), []))
                for row in cands:
                    if float(np.mean(T[row] == sig)) >= conf["dedup"]["duplicate_threshold"]:
                        cross_near += 1
                        err("near_dups", f"{did} ({s}) near-duplicates train doc {sig_rows['train'][row][0]}")
                        break

    # ---- reproducibility of split assignment
    corpus = C.DEDUP_DIR / "corpus.jsonl.gz"
    repro_mismatch = 0
    if corpus.exists():
        _, groups = group_table(corpus, conf["seed"])
        again = assign_splits(groups, split_report["ratios"], conf["seed"])
        for g, ss in group_split.items():
            if again.get(g) not in ss:
                repro_mismatch += 1
        if repro_mismatch:
            err("reproducibility", f"{repro_mismatch} groups get a different split when recomputed")
    else:
        warnings.append("dedup corpus missing; reproducibility not checked")

    for name in ["files", "schema", "ids", "unicode", "exact_dups", "groups", "near_dups", "txt_export",
                 "counts", "provenance", "tokens", "leakage", "reproducibility"]:
        checks[name] = "FAIL" if any(e.startswith(f"[{name}]") for e in errors) else "PASS"
    result = {"validated_at": C.now_iso(), "critical_errors": len(errors), "warnings": warnings,
              "checks": checks, "docs": dict(counts), "unique_ids": len(ids),
              "cross_split_near_duplicates": cross_near, "heldout_meme_leaks": leaks,
              "split_reproducibility_mismatches": repro_mismatch, "errors_sample": errors[:100]}
    C.atomic_write_json(C.REPORTS_DIR / "validation_report.json", result)
    for k, v in checks.items():
        print(f"  {v}  {k}")
    if errors:
        print(f"CRITICAL: {len(errors)} errors (first: {errors[0]})")
        C.mark_stage("validate", "failed", critical_errors=len(errors))
        return 1
    C.mark_stage("validate", "completed", report_file="data/pretraining/reports/validation_report.json",
                 docs=dict(counts))
    print(f"OK: {sum(counts.values())} documents validated, 0 critical errors")
    return 0


if __name__ == "__main__":
    sys.exit(run())
