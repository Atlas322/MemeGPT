"""Split stage: deterministic, group-aware, source-stratified splits.

Rules
* The unit of assignment is ``group_id`` (a near-duplicate / related-document
  group from the dedup stage), never a single paragraph or token range, so
  related documents cannot straddle train/val/test.
* Stratified per source: inside each source, groups are ordered by
  ``seeded_unit(seed=42, group_id)`` (a SHA-256 based number, independent of
  Python's hash randomization and of input order) and val/test are filled
  up to their share of that source's *reference tokens*; the rest is train.
  Every source therefore appears in every split in proportion.
* A group that spans several sources is assigned with the source of its
  first-ranked member, and the whole group follows that assignment.

Outputs (JSONL is canonical; TXT is derived):
  splits/{train,val,test}.jsonl  one document per line, full provenance
  splits/{train,val,test}.txt    document texts separated by a line that
                                 contains only DOC_SEPARATOR
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402

DOC_SEPARATOR = "<|endoftext|>"
SPLITS = ("train", "val", "test")

# Fields written to the final corpus (schema in README.md).
OUTPUT_FIELDS = [
    "id", "text", "language", "source", "source_url", "source_document_id", "license", "license_scope",
    "domain", "secondary_domains", "content_type", "register", "title", "character_count", "word_count",
    "ref_tokens", "content_hash", "quality_score", "lang_confidence", "conversational_rate", "cluster_id",
    "group_id", "split", "source_meta",
]


def assign_splits(groups: dict[str, dict], ratios: dict, seed: int) -> dict[str, str]:
    """groups: group_id -> {"source": str, "tokens": int}. Returns group_id -> split."""
    by_source: dict[str, list[str]] = defaultdict(list)
    for g, info in groups.items():
        by_source[info["source"]].append(g)
    out = {}
    for src, gids in sorted(by_source.items()):
        gids.sort(key=lambda g: (C.seeded_unit(seed, g), g))
        total = sum(groups[g]["tokens"] for g in gids)
        quota = {"val": ratios["val"] * total, "test": ratios["test"] * total}
        filled = {"val": 0, "test": 0}
        for g in gids:
            t = groups[g]["tokens"]
            if filled["val"] < quota["val"]:
                out[g] = "val"
                filled["val"] += t
            elif filled["test"] < quota["test"]:
                out[g] = "test"
                filled["test"] += t
            else:
                out[g] = "train"
    return out


def group_table(corpus: Path, seed: int) -> tuple[dict, dict]:
    """Pass 1: reference tokens per document and per group."""
    doc_tokens: dict[str, int] = {}
    groups: dict[str, dict] = {}
    batch, ids, metas = [], [], []

    def flush():
        for (did, gid, src), t in zip(metas, C.count_ref_tokens(batch)):
            doc_tokens[did] = t
            g = groups.setdefault(gid, {"source": src, "tokens": 0, "rank": None})
            # The group's source is that of its lowest-ranked (seeded) member.
            r = C.seeded_unit(seed, did)
            if g["rank"] is None or r < g["rank"]:
                g["rank"], g["source"] = r, src
            g["tokens"] += t
        batch.clear()
        metas.clear()

    for d in C.iter_jsonl(corpus):
        batch.append(d["text"])
        metas.append((d["id"], d["group_id"], d["source"]))
        if len(batch) >= 512:
            flush()
    flush()
    return doc_tokens, groups


def run(profile: str | None = None) -> dict:
    conf = C.load_config()
    if not C.stage_completed("deduplicate"):
        raise RuntimeError("deduplicate stage is not completed; run `corpus_manager.py deduplicate` first.")
    profile = profile or C.read_manifest().get("profile") or conf["active_profile"]
    ratios = conf["split"]["ratios_by_profile"][profile]
    seed = conf["seed"]
    corpus = C.DEDUP_DIR / "corpus.jsonl.gz"
    C.mark_stage("split", "running", profile=profile, ratios=ratios)
    try:
        doc_tokens, groups = group_table(corpus, seed)
        assignment = assign_splits(groups, ratios, seed)
        stats = {s: Counter() for s in SPLITS}
        src_stats = {s: defaultdict(Counter) for s in SPLITS}
        from contextlib import ExitStack

        with ExitStack() as stack:
            jw = {s: stack.enter_context(C.JsonlWriter(C.SPLITS_DIR / f"{s}.jsonl")) for s in SPLITS}
            tmp_txt = {}
            for s in SPLITS:
                ctx = C.atomic_path(C.SPLITS_DIR / f"{s}.txt")
                tmp_txt[s] = open(stack.enter_context(ctx), "w", encoding="utf-8")
            for d in C.iter_jsonl(corpus):
                if DOC_SEPARATOR in d["text"]:
                    raise RuntimeError(f"{d['id']}: text contains the document separator")
                split = assignment[d["group_id"]]
                d["split"] = split
                d["ref_tokens"] = doc_tokens[d["id"]]
                rec = {k: d.get(k) for k in OUTPUT_FIELDS}
                jw[split].write(rec)
                tmp_txt[split].write(d["text"] + "\n" + DOC_SEPARATOR + "\n")
                st = stats[split]
                st["docs"] += 1
                st["chars"] += d["character_count"]
                st["words"] += d["word_count"]
                st["ref_tokens"] += d["ref_tokens"]
                ss = src_stats[split][d["source"]]
                ss["docs"] += 1
                ss["ref_tokens"] += d["ref_tokens"]
            for f in tmp_txt.values():
                f.close()
        report = {"profile": profile, "seed": seed, "ratios": ratios, "groups": len(groups),
                  "separator": DOC_SEPARATOR,
                  "splits": {s: dict(stats[s]) for s in SPLITS},
                  "splits_by_source": {s: {k: dict(v) for k, v in src_stats[s].items()} for s in SPLITS}}
        for s in SPLITS:
            if C.count_jsonl(C.SPLITS_DIR / f"{s}.jsonl") != stats[s]["docs"]:
                raise RuntimeError(f"{s}.jsonl count mismatch")
    except BaseException as e:
        C.mark_stage("split", "failed", error=f"{type(e).__name__}: {e}")
        raise
    C.atomic_write_json(C.REPORTS_DIR / "split_report.json", report)
    C.mark_stage("split", "completed", report_file="data/pretraining/reports/split_report.json",
                 outputs=[C.file_fingerprint(C.SPLITS_DIR / f"{s}.{ext}") for s in SPLITS for ext in ("jsonl", "txt")])
    C.invalidate_after("split")
    for s in SPLITS:
        print(f"[split] {s}: {stats[s]['docs']} docs, {stats[s]['ref_tokens']:,} ref tokens", flush=True)
    return report


if __name__ == "__main__":
    run()
