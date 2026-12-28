"""Report stage: measure the final corpus, export review samples, and write
reports/quality_report.{json,md} and reports/corpus_summary.json.

Deterministic measurements (counts, distributions, rejection reasons) are
kept strictly separate from human/agent review findings. Agent reviews are
read from reports/agent_review/*.json if present; nothing is invented when
they are absent.

    python pipeline/pretraining/inspect_corpus.py            # full report
    python pipeline/pretraining/inspect_corpus.py --samples  # only export samples
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402
from split_corpus import SPLITS  # noqa: E402

SAMPLES_DIR = C.REPORTS_DIR / "samples"
AGENT_DIR = C.REPORTS_DIR / "agent_review"
LEN_BUCKETS = [(0, 64), (64, 256), (256, 1024), (1024, 4096), (4096, 10**9)]


def bucket(t: int) -> str:
    for lo, hi in LEN_BUCKETS:
        if lo <= t < hi:
            return f"{lo}-{hi if hi < 10**9 else 'inf'}"
    return "?"


def pct(c: Counter) -> dict:
    tot = sum(c.values()) or 1
    return {k: {"n": v, "pct": round(100 * v / tot, 2)} for k, v in c.most_common()}


def measure_splits() -> dict:
    by_src = defaultdict(Counter)
    dist = {k: Counter() for k in ("domain", "content_type", "register", "length_bucket_tokens", "source")}
    tok_by = {k: Counter() for k in ("domain", "content_type", "register", "source")}
    hosts = Counter()
    lengths = []
    for s in SPLITS:
        for d in C.iter_jsonl(C.SPLITS_DIR / f"{s}.jsonl"):
            src = d["source"]
            b = by_src[src]
            b["docs"] += 1
            b["chars"] += d["character_count"]
            b["words"] += d["word_count"]
            b["ref_tokens"] += d["ref_tokens"]
            for k in ("domain", "content_type", "register", "source"):
                dist[k][d[k]] += 1
                tok_by[k][d[k]] += d["ref_tokens"]
            dist["length_bucket_tokens"][bucket(d["ref_tokens"])] += 1
            lengths.append(d["ref_tokens"])
            if d.get("source_url") and src != "wikipedia_mn" and src != "commonvoice_mn":
                hosts[(urlparse(d["source_url"]).hostname or "").removeprefix("www.")] += 1
    lengths.sort()
    q = lambda p: lengths[min(len(lengths) - 1, int(p * len(lengths)))] if lengths else 0  # noqa: E731
    return {
        "by_source": {k: dict(v) for k, v in by_src.items()},
        "doc_distributions": {k: pct(v) for k, v in dist.items()},
        "token_distributions": {k: pct(v) for k, v in tok_by.items()},
        "ref_tokens_per_doc": {"p10": q(.1), "p50": q(.5), "p90": q(.9), "p99": q(.99),
                               "max": lengths[-1] if lengths else 0, "mean": round(sum(lengths) / max(len(lengths), 1), 1)},
        "web_hosts_distinct": len(hosts),
        "web_top_hosts": hosts.most_common(30),
        "web_top10_host_share_pct": round(100 * sum(c for _, c in hosts.most_common(10)) / max(sum(hosts.values()), 1), 2),
    }


def export_samples(seed: int) -> dict:
    """Stratified, seeded samples for independent quality review."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    pools = defaultdict(list)
    for s in SPLITS:
        for d in C.iter_jsonl(C.SPLITS_DIR / f"{s}.jsonl"):
            key = d["source"]
            pools[key].append(d)
            if d["register"] == "conversational":
                pools["register_conversational"].append(d)
    quota = {"wikipedia_mn": 25, "fineweb2_khk": 40, "commonvoice_mn": 25, "register_conversational": 20}
    written = {}
    for key, docs in pools.items():
        docs.sort(key=lambda d: C.seeded_unit(seed, "sample|" + d["id"]))
        pick = docs[: quota.get(key, 20)]
        path = SAMPLES_DIR / f"accepted_{key}.jsonl"
        with C.JsonlWriter(path) as w:
            for d in pick:
                w.write({"id": d["id"], "source": d["source"], "domain": d["domain"],
                         "content_type": d["content_type"], "register": d["register"],
                         "source_url": d.get("source_url"), "text": d["text"][:1500]})
        written[path.name] = len(pick)
    # Rejected samples (to look for false positives in the filters)
    rej = []
    for p in sorted(glob.glob(str(C.REJECTED_DIR / "clean" / "*.jsonl.gz"))) + \
            sorted(glob.glob(str(C.REJECTED_DIR / "language" / "*.jsonl.gz"))) + \
            sorted(glob.glob(str(C.REJECTED_DIR / "quarantine" / "*.jsonl.gz"))):
        for r in C.iter_jsonl(Path(p)):
            rej.append({"id": r["id"], "source": r["source"], "stage": r["stage"], "reason": r["reason"],
                        "source_url": r.get("source_url"), "text_preview": r.get("text_preview", "")[:400]})
    by_reason = defaultdict(list)
    for r in rej:
        by_reason[r["reason"]].append(r)
    path = SAMPLES_DIR / "rejected_by_reason.jsonl"
    n = 0
    with C.JsonlWriter(path) as w:
        for reason, rs in sorted(by_reason.items()):
            rs.sort(key=lambda r: C.seeded_unit(seed, "rej|" + r["id"]))
            for r in rs[:6]:
                w.write(r)
                n += 1
    written[path.name] = n
    C.atomic_write_json(SAMPLES_DIR / "rejection_volumes.json",
                        {r: len(v) for r, v in sorted(by_reason.items(), key=lambda kv: -len(kv[1]))})
    return written


def load_agent_reviews() -> list[dict]:
    out = []
    for p in sorted(AGENT_DIR.glob("*.json")) if AGENT_DIR.exists() else []:
        out.append(C.load_json(p))
    return out


def collect_rejections(clean: dict, lang: dict, dedup: dict) -> dict:
    tot = Counter()
    for s in clean.values():
        tot.update({f"clean:{k}": v for k, v in s["rejected"].items()})
    for s in lang.values():
        tot.update({f"language:{k}": v for k, v in s["rejected_by_reason"].items()})
    if dedup:
        tot["dedup:exact_duplicate"] += dedup["exact_duplicates_removed"]
        tot["dedup:near_duplicate"] += dedup["near_duplicates_removed"]
        tot["dedup:heldout_meme_overlap"] += dedup["heldout_meme_overlap_removed"]
    return dict(tot.most_common())


def write_md(q: dict) -> str:
    S = q["summary"]
    L = ["# MemeGPT v3 — Mongolian pretraining corpus quality report", "",
         f"Generated {q['generated_at']} · profile **{q['profile']}** · reference tokenizer "
         f"`{q['reference_tokenizer']}` (MemeGPT v2, vocab 4000; counts WILL change with Tokenizer v3).", "",
         "## 1. Deterministic measurements", "",
         "| Metric | Value |", "|---|---|"]
    for k, v in S.items():
        L.append(f"| {k} | {v:,} |" if isinstance(v, int) else f"| {k} | {v} |")
    L += ["", "### Per source (final corpus)", "", "| Source | Collected | Accepted (final) | Chars | Ref tokens | License |",
          "|---|---|---|---|---|---|"]
    for src, s in q["per_source"].items():
        L.append(f"| {src} | {s['collected_docs']:,} | {s['final_docs']:,} | {s['final_chars']:,} | "
                 f"{s['final_ref_tokens']:,} | {s['license']} |")
    L += ["", "### Splits", "", "| Split | Docs | Ref tokens |", "|---|---|---|"]
    for s, v in q["splits"].items():
        L.append(f"| {s} | {v['docs']:,} | {v['ref_tokens']:,} |")
    L += ["", "### Rejection / removal reasons (documents)", "", "| Reason | Docs |", "|---|---|"]
    for k, v in q["rejections"].items():
        L.append(f"| {k} | {v:,} |")
    for name in ("domain", "content_type", "register", "source"):
        L += ["", f"### Token share by {name} (heuristic labels)", "", "| Label | Ref tokens | % |", "|---|---|---|"]
        for k, v in q["corpus"]["token_distributions"][name].items():
            L.append(f"| {k} | {v['n']:,} | {v['pct']} |")
    L += ["", "### Document length (reference tokens)", "", f"`{json.dumps(q['corpus']['ref_tokens_per_doc'])}`", "",
          "| Bucket | Docs | % |", "|---|---|---|"]
    for k, v in sorted(q["corpus"]["doc_distributions"]["length_bucket_tokens"].items(),
                       key=lambda kv: int(kv[0].split("-")[0])):
        L.append(f"| {k} | {v['n']:,} | {v['pct']} |")
    L += ["", f"Distinct web hosts: {q['corpus']['web_hosts_distinct']}; top-10 host share "
          f"{q['corpus']['web_top10_host_share_pct']}%.", "",
          "### Validation", "", f"`{json.dumps(q['validation'].get('checks', {}))}`", "",
          "## 2. Independent review (agents / humans)", ""]
    if not q["reviews"]:
        L.append("_No review results recorded yet._")
    for r in q["reviews"]:
        L += [f"### {r.get('reviewer')} — {r.get('scope')}", "",
              f"Sample size: {r.get('sample_size')} · method: {r.get('method')}", ""]
        for k in ("ratings", "findings", "false_positives", "false_negatives", "issues"):
            if r.get(k):
                L.append(f"**{k}**:")
                vals = r[k] if isinstance(r[k], list) else [f"{a}: {b}" for a, b in r[k].items()]
                L += [f"- {x}" if isinstance(x, str) else f"- {json.dumps(x, ensure_ascii=False)}" for x in vals]
                L.append("")
    L += ["## 3. Known limitations", ""] + [f"- {x}" for x in q["limitations"]]
    return "\n".join(L) + "\n"


def run(samples_only: bool = False) -> dict:
    conf = C.load_config()
    written = export_samples(conf["seed"])
    print(f"[report] samples: {written}")
    if samples_only:
        return {}
    man = C.read_manifest()
    clean = C.load_json(C.REPORTS_DIR / "clean_stats.json", {})
    lang = C.load_json(C.REPORTS_DIR / "language_stats.json", {})
    dedup = C.load_json(C.REPORTS_DIR / "dedup_report.json", {})
    split = C.load_json(C.REPORTS_DIR / "split_report.json", {})
    val = C.load_json(C.REPORTS_DIR / "validation_report.json", {})
    corpus = measure_splits()
    per_source = {}
    for src, scfg in conf["sources"].items():
        fs = corpus["by_source"].get(src, {})
        per_source[src] = {
            "collected_docs": man["sources"].get(src, {}).get("raw_docs", 0),
            "after_clean_docs": clean.get(src, {}).get("kept_docs"),
            "after_language_docs": lang.get(src, {}).get("kept_docs"),
            "final_docs": fs.get("docs", 0), "final_chars": fs.get("chars", 0), "final_words": fs.get("words", 0),
            "final_ref_tokens": fs.get("ref_tokens", 0), "license": scfg["license"],
            "revision": man["sources"].get(src, {}).get("revision"),
            "clean_rejections": clean.get(src, {}).get("rejected"),
            "language_rejections": lang.get(src, {}).get("rejected_by_reason"),
            "dedup": dedup.get("per_source", {}).get(src),
        }
    tot = lambda k: sum(v.get(k, 0) for v in corpus["by_source"].values())  # noqa: E731
    collected = sum(p["collected_docs"] for p in per_source.values())
    summary = {
        "total_collected_documents": collected,
        "accepted_documents_final": tot("docs"),
        "rejected_or_removed_documents": collected - tot("docs"),
        "exact_duplicates_removed": dedup.get("exact_duplicates_removed", 0),
        "near_duplicates_removed": dedup.get("near_duplicates_removed", 0),
        "heldout_meme_overlap_removed": dedup.get("heldout_meme_overlap_removed", 0),
        "total_characters": tot("chars"), "total_words": tot("words"), "total_reference_tokens": tot("ref_tokens"),
        "disk_bytes_data_pretraining": C.dir_size_bytes(C.PT_DIR),
        "disk_bytes_splits": C.dir_size_bytes(C.SPLITS_DIR),
        "disk_bytes_raw": C.dir_size_bytes(C.RAW_DIR),
        "disk_bytes_downloads": C.dir_size_bytes(C.DOWNLOAD_DIR) if C.DOWNLOAD_DIR.exists() else 0,
    }
    limitations = [
        "Reference token counts use the MemeGPT v2 tokenizer (trained on ~400K tokens of meme text); "
        "Mongolian prose tokenizes at ~2.5-2.9 chars/token. Counts will change after Tokenizer v3.",
        "Domain, register and content_type are keyword/URL heuristics, not human labels.",
        "Web text is FineWeb-2 only (HPLT 2.0 khk_Cyrl rejected for systematic homoglyph corruption; "
        "CulturaX/OSCAR gated; mC4/MADLAD/GlotCC redundant and not collected).",
        "Truly conversational/informal Mongolian is scarce in openly licensed sources; Common Voice "
        "sentences are the only dedicated dialogue-like source and are small.",
        "Wikipedia comes from the 2023-11-01 HF export, not the latest (2026-12) dump.",
        "Per-page copyright of web documents is unknown; only dataset-level licenses (ODC-By) are verified.",
        "Agent reviews describe earlier corpus versions: round 1 (accepted + rejected samples) was run before "
        "the review-driven rule fixes; round 2 after most fixes but before the final homoglyph-distinct and "
        "url_heavy changes. No review was re-run on the exact final version.",
        "Review ratings are LLM-subagent judgements on small samples (110, 81, 154 records), not native-speaker "
        "human evaluation; humor/naturalness still needs human review.",
        "Hard-wrapped lines / mid-word line breaks in some web pages are not repaired (joining lines would "
        "risk merging list items).",
    ]
    q = {
        "generated_at": C.now_iso(), "profile": man.get("profile"),
        "reference_tokenizer": str(C.REF_TOKENIZER_PATH.relative_to(C.ROOT)),
        "summary": summary, "per_source": per_source, "splits": split.get("splits", {}),
        "splits_by_source": split.get("splits_by_source", {}),
        "rejections": collect_rejections(clean, lang, dedup),
        "language": {src: {"detected_language": v["detected_language"], "accept_path": v["accept_path"]}
                     for src, v in lang.items()},
        "corpus": corpus,
        "dedup": {k: v for k, v in dedup.items() if k not in ("leakage_details", "per_source")},
        "leakage": {"heldout_removed": dedup.get("heldout_meme_overlap_removed"),
                    "details": dedup.get("leakage_details"),
                    "meme_train_overlap_reported_only": dedup.get("meme_train_overlap_docs_kept_reported_only"),
                    "validator_cross_split_near_dups": val.get("cross_split_near_duplicates"),
                    "validator_heldout_leaks": val.get("heldout_meme_leaks")},
        "validation": val, "samples": written, "reviews": load_agent_reviews(),
        "limitations": limitations,
    }
    C.atomic_write_json(C.REPORTS_DIR / "quality_report.json", q)
    C.atomic_write_text(C.REPORTS_DIR / "quality_report.md", write_md(q))
    C.atomic_write_json(C.REPORTS_DIR / "corpus_summary.json", {"summary": summary, "per_source": per_source,
                                                                "splits": q["splits"]})
    C.mark_stage("report", "completed", files=["data/pretraining/reports/quality_report.json",
                                                "data/pretraining/reports/quality_report.md"])
    print(json.dumps(summary, indent=2))
    return q


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", action="store_true")
    a = ap.parse_args()
    run(a.samples)
