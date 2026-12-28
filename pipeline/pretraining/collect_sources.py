"""Collect stage: run every *approved* source adapter for the active profile.

Only sources listed in ``config.json -> sources`` are collected. That list
contains exclusively sources classified ``approved`` in
``reports/source_catalog.json``; anything requiring review is never
downloaded automatically. The stage is marked completed only after every
raw part file was re-opened and its documents counted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402
from collect_huggingface import collect_source  # noqa: E402


def approved_sources(conf: dict) -> list[str]:
    catalog = C.load_json(C.REPORTS_DIR / "source_catalog.json")
    if catalog is None:
        raise RuntimeError("reports/source_catalog.json missing: run research_sources.py first.")
    status = {s["source_key"]: s["classification"] for s in catalog["sources"] if s.get("source_key")}
    out = []
    for src in conf["sources"]:
        if status.get(src) != "approved":
            raise RuntimeError(f"Source '{src}' is configured but not 'approved' in the catalog "
                               f"(status={status.get(src)}). Refusing to collect.")
        out.append(src)
    return out


def validate_raw_parts(parts: list[str]) -> dict:
    n_docs = n_chars = 0
    for rel in parts:
        p = C.ROOT / rel
        if not p.exists():
            raise RuntimeError(f"raw part missing: {rel}")
        for d in C.iter_jsonl(p):
            if not d.get("id") or not isinstance(d.get("text"), str):
                raise RuntimeError(f"invalid raw document in {rel}")
            n_docs += 1
            n_chars += len(d["text"])
    return {"docs": n_docs, "chars": n_chars}


def run(profile: str | None = None, only: list[str] | None = None) -> dict:
    conf = C.load_config()
    profile = profile or conf["active_profile"]
    C.ensure_disk_space(0, conf["min_free_disk_gb"])
    sources = approved_sources(conf)
    if only:
        sources = [s for s in sources if s in only]
    C.mark_stage("collect", "running", profile=profile)
    C.update_manifest(lambda m: m.update({"profile": profile}))
    summary = {}
    try:
        for src in sources:
            res = collect_source(src, conf, profile)
            check = validate_raw_parts(res["parts"])
            res.update(check)
            summary[src] = res
            C.update_manifest(lambda m, src=src, res=res: m["sources"].setdefault(src, {}).update(
                {"active_parts": res["parts"], "raw_docs": res["docs"], "raw_chars": res["chars"],
                 "collect_filter_stats": res["filter_stats"], "collected_at": C.now_iso()}))
            print(f"[collect] {src}: {res['docs']} docs, {res['chars']/1e6:.2f}M chars "
                  f"in {len(res['parts'])} parts", flush=True)
    except BaseException as e:
        C.mark_stage("collect", "failed", error=f"{type(e).__name__}: {e}")
        raise
    if only and set(only) != set(C.load_config()["sources"]):
        C.mark_stage("collect", "partial", sources_done=sorted(summary))
    else:
        C.mark_stage("collect", "completed", profile=profile,
                     totals={s: {"docs": r["docs"], "chars": r["chars"]} for s, r in summary.items()},
                     raw_disk_bytes=C.dir_size_bytes(C.RAW_DIR),
                     download_disk_bytes=C.dir_size_bytes(C.DOWNLOAD_DIR) if C.DOWNLOAD_DIR.exists() else 0)
        C.invalidate_after("collect")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=["pilot", "production"])
    ap.add_argument("--only", nargs="*", help="collect only these source keys")
    a = ap.parse_args()
    run(a.profile, a.only)
