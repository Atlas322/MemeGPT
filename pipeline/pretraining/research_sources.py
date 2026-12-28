"""Source research catalog for the Mongolian pretraining corpus.

The catalog below records facts that were verified on 2026-12-25 either
(a) live through the Hugging Face Hub API / file listings, or
(b) by a research pass over official pages (evidence URLs recorded).

``--verify`` re-queries the Hugging Face API for every HF-hosted entry and
records the live gated status, license tag and Mongolian file presence, so
the catalog can be re-validated at any time. Nothing is inferred: fields
that could not be verified are ``null`` and explained in ``notes``.

Classification:
  approved         permissions sufficiently verified; collected automatically
  requires_review  usable in principle, but gated / unclear license / terms
                   must be accepted by a human; NOT downloaded automatically
  unavailable      no Mongolian data, or not reachable
  rejected         unsuitable (synthetic/machine-translated, benchmark data,
                   non-commercial-only, or disallowed source)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402

CATALOG_JSON = C.REPORTS_DIR / "source_catalog.json"
RESEARCH_MD = C.REPORTS_DIR / "source_research.md"
EXTRA_JSON = Path(__file__).resolve().parent / "source_catalog_extra.json"

# Entries verified through the HF API (gated flag, license tags, file trees,
# parquet footers read remotely). Sizes are the actual LFS file sizes.
HF_SOURCES = [
    {
        "source_key": "wikipedia_mn",
        "name": "Mongolian Wikipedia (wikimedia/wikipedia, 20231101.mn)",
        "official_url": "https://huggingface.co/datasets/wikimedia/wikipedia",
        "download": "hf://datasets/wikimedia/wikipedia/20231101.mn/train-00000-of-00001.parquet",
        "hf_repo": "wikimedia/wikipedia",
        "hf_mn_path": "20231101.mn",
        "mn_config": "20231101.mn",
        "doc_count": 24048,
        "doc_count_evidence": "parquet footer num_rows",
        "size": "41.5 MB parquet",
        "license": "CC-BY-SA-3.0 AND GFDL",
        "license_evidence": "HF dataset card license tags (license:cc-by-sa-3.0, license:gfdl)",
        "redistribution": "Allowed with attribution and share-alike (derived text must stay CC BY-SA).",
        "training_use": "Permitted; attribution via per-article source_url.",
        "auth_required": False,
        "quality": "High (edited encyclopedic text); formal register; many short stubs.",
        "category": "encyclopedic",
        "overlap": "Web crawls (FineWeb-2, HPLT, CulturaX, mC4) contain Wikipedia mirrors/copies.",
        "classification": "approved",
        "reason": "Open license, verified availability, pre-parsed plain text.",
    },
    {
        "source_key": "fineweb2_khk",
        "name": "FineWeb-2 (HuggingFaceFW/fineweb-2, khk_Cyrl)",
        "official_url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2",
        "download": "hf://datasets/HuggingFaceFW/fineweb-2/data/khk_Cyrl/train/000_00000.parquet",
        "hf_repo": "HuggingFaceFW/fineweb-2",
        "hf_mn_path": "data/khk_Cyrl",
        "mn_config": "khk_Cyrl (Halh Mongolian, Cyrillic)",
        "doc_count": 1622882,
        "doc_count_evidence": "parquet footer num_rows of train/000_00000.parquet (1623 row groups)",
        "size": "2775.6 MB parquet (train) + 26.7 MB (test); 5332 MB in khk_Cyrl_removed (filtered-out docs)",
        "license": "ODC-By-1.0",
        "license_evidence": "HF dataset card license tag (license:odc-by)",
        "redistribution": "Dataset compilation under ODC-By (attribution). Underlying pages keep original copyright.",
        "training_use": "Released for LM pretraining; use also subject to Common Crawl Terms of Use.",
        "auth_required": False,
        "quality": "Medium-high: GlotLID language ID, quality filters, per-dump MinHash dedup already applied.",
        "category": "web (news, blogs, forums, commercial, government)",
        "overlap": "High with HPLT, CulturaX, mC4, MADLAD-400, GlotCC (all Common Crawl derived).",
        "classification": "approved",
        "reason": "Open dataset license, not gated, verified Mongolian subset; subset streamed by row group.",
    },
    {
        "source_key": "hplt2_khk",
        "name": "HPLT v2.0 cleaned (HPLT/HPLT2.0_cleaned, khk_Cyrl)",
        "official_url": "https://huggingface.co/datasets/HPLT/HPLT2.0_cleaned",
        "download": "hf://datasets/HPLT/HPLT2.0_cleaned/khk_Cyrl/train-000NN-of-00028.parquet",
        "hf_repo": "HPLT/HPLT2.0_cleaned",
        "hf_mn_path": "khk_Cyrl",
        "mn_config": "khk_Cyrl",
        "doc_count": None,
        "doc_count_evidence": "28 shards; shard 00000 has 75,750 rows (parquet footer). Total not summed.",
        "size": "6228.0 MB parquet (28 shards)",
        "license": "CC0-1.0",
        "license_evidence": "HF dataset card license tag (license:cc0-1.0)",
        "redistribution": "CC0 for the packaging; HPLT does not claim copyright over crawled text; takedown policy.",
        "training_use": "Released for LM training. Per-document robots.txt status provided; 'disallowed' docs are dropped.",
        "auth_required": False,
        "quality": "UNUSABLE: systematic Latin-homoglyph substitution (e.g. 'MoHroл yлcыH' for 'Монгол улсын').",
        "category": "web",
        "overlap": "High with FineWeb-2 / CulturaX / mC4 (Common Crawl).",
        "classification": "rejected",
        "reason": "License is fine (CC0), but the khk_Cyrl text is systematically corrupted: Cyrillic letters "
                  "replaced by Latin look-alikes (н->H, г->r, у->y, т->T, с->c ...). Measured on 2026-12-25: "
                  "5 row groups from shards 0, 5, 14, 20, 27 -> 5000/5000 docs have >2% mixed-script words "
                  "(FineWeb-2: 29/2000, Wikipedia: 5/700). Case is lost (lowercase н -> Latin 'H'), so a "
                  "reverse mapping would be a lossy rewrite of the text; not attempted.",
        "evidence_sample": "data/pretraining/rejected/source_evidence/hplt2_khk_sample/part-014-rg00003.jsonl.gz",
    },
    {
        "source_key": None,
        "name": "CulturaX (uonlp/CulturaX, mn)",
        "official_url": "https://huggingface.co/datasets/uonlp/CulturaX",
        "download": "hf://datasets/uonlp/CulturaX/mn/mn_part_0000{0..3}.parquet",
        "hf_repo": "uonlp/CulturaX",
        "hf_mn_path": "mn",
        "mn_config": "mn",
        "doc_count": None,
        "size": "5724.4 MB parquet (4 parts)",
        "license": None,
        "license_evidence": "No license tag on the HF card metadata; card terms must be accepted (gated=auto).",
        "redistribution": "Unverified (gated terms not accepted).",
        "training_use": "Unverified.",
        "auth_required": True,
        "quality": "mC4 + OSCAR derived, cleaned and deduplicated (per paper).",
        "category": "web",
        "overlap": "Very high with mC4/OSCAR/FineWeb-2.",
        "classification": "requires_review",
        "reason": "Gated: requires HF login and accepting terms. Not bypassed; also largely redundant with FineWeb-2.",
    },
    {
        "source_key": None,
        "name": "OSCAR 23.01 / 22.01 (oscar-corpus, mn)",
        "official_url": "https://huggingface.co/datasets/oscar-corpus/OSCAR-2301",
        "download": "hf://datasets/oscar-corpus/OSCAR-2301/mn_meta/*.jsonl.zst",
        "hf_repo": "oscar-corpus/OSCAR-2301",
        "hf_mn_path": "mn_meta",
        "mn_config": "mn",
        "doc_count": None,
        "size": None,
        "license": "CC0-1.0 (packaging, per card tag)",
        "license_evidence": "HF card license tag license:cc0-1.0",
        "redistribution": "Packaging CC0; content copyright retained by owners.",
        "training_use": "Requires manual access approval.",
        "auth_required": True,
        "quality": "Common Crawl web text with ungoliant quality annotations.",
        "category": "web",
        "overlap": "Very high with other CC-derived corpora.",
        "classification": "requires_review",
        "reason": "gated=manual (human approval by maintainers). Not bypassed.",
    },
    {
        "source_key": None,
        "name": "mC4 (allenai/c4 multilingual, mn)",
        "official_url": "https://huggingface.co/datasets/allenai/c4",
        "download": "hf://datasets/allenai/c4/multilingual/c4-mn.tfrecord-000NN-of-00128.json.gz",
        "hf_repo": "allenai/c4",
        "hf_mn_path": "multilingual/c4-mn",
        "mn_config": "mn",
        "doc_count": None,
        "size": "4399.6 MB (129 json.gz files incl. validation)",
        "license": "ODC-By-1.0",
        "license_evidence": "HF card license tag license:odc-by",
        "redistribution": "ODC-By; underlying content per Common Crawl terms.",
        "training_use": "Permitted (ODC-By).",
        "auth_required": False,
        "quality": "Known to be noisy for low-resource languages (cld3 LID, light filtering).",
        "category": "web",
        "overlap": "Very high with FineWeb-2/HPLT.",
        "classification": "approved",
        "reason": "Open license. Not collected yet: FineWeb-2 + HPLT already exceed targets with better filtering.",
        "collected": False,
    },
    {
        "source_key": None,
        "name": "MADLAD-400 (allenai/MADLAD-400, mn)",
        "official_url": "https://huggingface.co/datasets/allenai/MADLAD-400",
        "download": "hf://datasets/allenai/MADLAD-400/data/mn/mn_clean_0000.jsonl.gz",
        "hf_repo": "allenai/MADLAD-400",
        "hf_mn_path": "data/mn",
        "mn_config": "mn (clean + noisy)",
        "doc_count": None,
        "size": "1682.9 MB clean + 3711.2 MB noisy (jsonl.gz)",
        "license": "ODC-By-1.0",
        "license_evidence": "HF card license tag license:odc-by",
        "redistribution": "ODC-By; underlying content per Common Crawl terms.",
        "training_use": "Permitted (ODC-By).",
        "auth_required": False,
        "quality": "Document-level audited CC corpus; 'clean' split preferred.",
        "category": "web",
        "overlap": "Very high with FineWeb-2/HPLT.",
        "classification": "approved",
        "reason": "Open license. Not collected: a single 1.68 GB gzip stream cannot be range-read; redundant at 10M tokens.",
        "collected": False,
    },
    {
        "source_key": None,
        "name": "GlotCC v1 (cis-lmu/GlotCC-V1, khk-Cyrl)",
        "official_url": "https://huggingface.co/datasets/cis-lmu/GlotCC-V1",
        "download": "hf://datasets/cis-lmu/GlotCC-V1/v1.0/khk-Cyrl/khk-Cyrl_0.parquet",
        "hf_repo": "cis-lmu/GlotCC-V1",
        "hf_mn_path": "v1.0/khk-Cyrl",
        "mn_config": "khk-Cyrl",
        "doc_count": 131559,
        "doc_count_evidence": "parquet footer num_rows",
        "size": "601.5 MB parquet (one 1.37 GB row group)",
        "license": "CC0-1.0 (packaging, per card tag)",
        "license_evidence": "HF card license tag license:cc0-1.0",
        "redistribution": "Packaging CC0; content copyright retained by owners.",
        "training_use": "Permitted per card.",
        "auth_required": False,
        "quality": "GlotLID-filtered Common Crawl.",
        "category": "web",
        "overlap": "High with FineWeb-2 (same LID family, CC source).",
        "classification": "approved",
        "reason": "Open. Not collected: single row group forces a full 601 MB download; redundant with FineWeb-2.",
        "collected": False,
    },
    {
        "source_key": None,
        "name": "CC-100 (statmt/cc100, mn)",
        "official_url": "https://huggingface.co/datasets/statmt/cc100",
        "download": "script-based loader (cc100.py) pointing to data.statmt.org/cc-100/",
        "hf_repo": "statmt/cc100",
        "hf_mn_path": None,
        "mn_config": "lang=mn",
        "doc_count": None,
        "size": None,
        "license": None,
        "license_evidence": "HF card license tag license:unknown",
        "redistribution": "Unknown.",
        "training_use": "Unknown.",
        "auth_required": False,
        "quality": "Line-level CC text, documents separated by blank lines; older (2018) snapshot.",
        "category": "web",
        "overlap": "High with other CC corpora.",
        "classification": "requires_review",
        "reason": "License listed as unknown on the HF card.",
    },
    {
        "source_key": None,
        "name": "Bactrian-X (MBZUAI/Bactrian-X, mn)",
        "official_url": "https://huggingface.co/datasets/MBZUAI/Bactrian-X",
        "download": None,
        "hf_repo": "MBZUAI/Bactrian-X",
        "hf_mn_path": None,
        "mn_config": "mn",
        "doc_count": None,
        "size": None,
        "license": "CC-BY-NC-4.0",
        "license_evidence": "HF card license tag license:cc-by-nc-4.0",
        "redistribution": "Non-commercial only.",
        "training_use": "Non-commercial only.",
        "auth_required": False,
        "quality": "Machine-translated instructions + model-generated responses.",
        "category": "synthetic instructions",
        "overlap": None,
        "classification": "rejected",
        "reason": "Machine-translated / model-generated (synthetic) and non-commercial license.",
    },
    {
        "source_key": None,
        "name": "FLORES+ (openlanguagedata/flores_plus, khk_Cyrl)",
        "official_url": "https://huggingface.co/datasets/openlanguagedata/flores_plus",
        "download": None,
        "hf_repo": "openlanguagedata/flores_plus",
        "hf_mn_path": "dev/khk_Cyrl.jsonl",
        "mn_config": "khk_Cyrl",
        "doc_count": None,
        "size": None,
        "license": "CC-BY-SA-4.0",
        "license_evidence": "HF card license tag",
        "redistribution": "CC BY-SA 4.0.",
        "training_use": "Gated (auto); it is an evaluation benchmark.",
        "auth_required": True,
        "quality": "Professional translation of English Wikimedia sentences.",
        "category": "evaluation benchmark (translated)",
        "overlap": None,
        "classification": "rejected",
        "reason": "Translated benchmark data; training on it contaminates future evaluation.",
    },
    {
        "source_key": None,
        "name": "HPLT v3.0 (HPLT/HPLT3.0)",
        "official_url": "https://huggingface.co/datasets/HPLT/HPLT3.0",
        "download": None,
        "hf_repo": "HPLT/HPLT3.0",
        "hf_mn_path": None,
        "mn_config": "khk listed in card",
        "doc_count": None,
        "size": None,
        "license": "CC0-1.0 (card tag)",
        "license_evidence": "HF card license tag",
        "redistribution": "As HPLT 2.0.",
        "training_use": "As HPLT 2.0.",
        "auth_required": False,
        "quality": "Newer, larger release with register labels for some languages.",
        "category": "web",
        "overlap": "Superset-like overlap with HPLT 2.0.",
        "classification": "requires_review",
        "reason": "HF repo contains only README; data hosted off-HF. Download path not verified in this pass.",
    },
]


def verify_hf(entry: dict) -> dict:
    import requests

    repo = entry["hf_repo"]
    r = requests.get(f"https://huggingface.co/api/datasets/{repo}", timeout=60)
    j = r.json()
    if "error" in j:
        return {"reachable": False, "error": j["error"]}
    out = {
        "reachable": True,
        "gated": j.get("gated"),
        "license_tags": [t.split(":", 1)[1] for t in j.get("tags", []) if t.startswith("license:")],
        "revision": j.get("sha"),
        "last_modified": j.get("lastModified"),
    }
    if entry.get("hf_mn_path"):
        sib = [s["rfilename"] for s in j.get("siblings", [])]
        out["mn_files_present"] = any(s.startswith(entry["hf_mn_path"]) for s in sib)
    return out


def build(verify: bool) -> dict:
    entries = [dict(e) for e in HF_SOURCES]
    extra = C.load_json(EXTRA_JSON, default=[])
    entries += extra
    if verify:
        for e in entries:
            if e.get("hf_repo"):
                try:
                    e["live_check"] = verify_hf(e)
                except Exception as ex:  # network failure is recorded, not hidden
                    e["live_check"] = {"reachable": None, "error": f"{type(ex).__name__}: {ex}"}
                e["live_check"]["checked_at"] = C.now_iso()
                lc = e["live_check"]
                # Safety: an approved HF source that became gated is downgraded.
                if e["classification"] == "approved" and lc.get("gated"):
                    e["classification"] = "requires_review"
                    e["reason"] += " [downgraded: now gated]"
    counts = {}
    for e in entries:
        counts[e["classification"]] = counts.get(e["classification"], 0) + 1
    return {"generated_at": C.now_iso(), "verification_date": "2026-12-25",
            "classification_counts": counts, "sources": entries}


def write_markdown(cat: dict) -> str:
    lines = ["# Mongolian pretraining corpus — source research", "",
             f"Generated: {cat['generated_at']}. Facts verified on {cat['verification_date']} via the "
             "Hugging Face Hub API (gated flag, license tags, file listings, remote parquet footers) and "
             "official pages (evidence URLs per entry). Unverified fields are `null`.", "",
             "Classification counts: " + ", ".join(f"{k}={v}" for k, v in sorted(cat["classification_counts"].items())),
             "", "| Source | Class | License | Size | Auth | Reason |", "|---|---|---|---|---|---|"]
    for e in cat["sources"]:
        lines.append(f"| {e['name']} | **{e['classification']}** | {e.get('license') or 'unknown'} | "
                     f"{e.get('size') or '?'} | {'yes' if e.get('auth_required') else 'no'} | {e['reason']} |")
    lines += ["", "## Details", ""]
    for e in cat["sources"]:
        lines.append(f"### {e['name']}")
        for k in ["official_url", "download", "mn_config", "doc_count", "size", "license", "license_evidence",
                  "redistribution", "training_use", "auth_required", "quality", "category", "overlap",
                  "classification", "reason", "notes"]:
            if k in e and e[k] is not None:
                lines.append(f"- **{k}**: {e[k]}")
        if e.get("live_check"):
            lines.append(f"- **live_check**: `{json.dumps(e['live_check'], ensure_ascii=False)}`")
        lines.append("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="re-query the HF API for HF-hosted sources")
    a = ap.parse_args()
    cat = build(a.verify)
    C.atomic_write_json(CATALOG_JSON, cat)
    C.atomic_write_text(RESEARCH_MD, write_markdown(cat))
    print(f"wrote {CATALOG_JSON.relative_to(C.ROOT)} ({len(cat['sources'])} sources: {cat['classification_counts']})")
