"""MemeGPT v3 pretraining corpus manager.

    python pipeline/pretraining/corpus_manager.py status
    python pipeline/pretraining/corpus_manager.py research [--verify]
    python pipeline/pretraining/corpus_manager.py collect [--profile pilot|production]
    python pipeline/pretraining/corpus_manager.py clean
    python pipeline/pretraining/corpus_manager.py filter
    python pipeline/pretraining/corpus_manager.py deduplicate
    python pipeline/pretraining/corpus_manager.py split
    python pipeline/pretraining/corpus_manager.py validate
    python pipeline/pretraining/corpus_manager.py report
    python pipeline/pretraining/corpus_manager.py resume [--profile ...]
    python pipeline/pretraining/corpus_manager.py run-all [--profile ...]

Stage state lives in data/pretraining/manifests/pipeline_manifest.json. A
stage is "completed" only after its outputs were re-read and validated;
re-running a stage marks all later stages "stale". ``resume`` runs, in
order, every stage that is not completed (collection itself is resumable
at row-group granularity, so an interrupted download continues).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402


def cmd_status(_a) -> int:
    m = C.read_manifest()
    conf = C.load_config()
    print(f"profile: {m.get('profile')}  (config active_profile: {conf['active_profile']})")
    print(f"disk free: {C.disk_free_bytes()/1e9:.2f} GB; data/pretraining uses "
          f"{C.dir_size_bytes(C.PT_DIR)/1e6:.1f} MB")
    for st in C.STAGES:
        s = m["stages"].get(st, {})
        extra = s.get("error") or s.get("stale_reason") or ""
        print(f"  {st:<12} {s.get('status', 'pending'):<10} {s.get('updated_at', ''):<26} {extra}")
    for src, info in m.get("sources", {}).items():
        if src in conf["sources"]:
            print(f"  source {src:<16} raw_docs={info.get('raw_docs')} parts={len(info.get('active_parts', []))} "
                  f"revision={str(info.get('revision'))[:10]}")
    return 0


def _stage_fn(stage: str, a):
    if stage == "collect":
        import collect_sources
        return lambda: collect_sources.run(getattr(a, "profile", None))
    if stage == "clean":
        import clean_corpus
        return clean_corpus.run
    if stage == "filter":
        import filter_language
        return filter_language.run
    if stage == "deduplicate":
        import deduplicate
        return deduplicate.run
    if stage == "split":
        import split_corpus
        return lambda: split_corpus.run(getattr(a, "profile", None))
    if stage == "validate":
        import validate_corpus
        def v():
            rc = validate_corpus.run()
            if rc:
                raise SystemExit(rc)
        return v
    if stage == "report":
        import inspect_corpus
        return inspect_corpus.run
    raise ValueError(stage)


def run_stage(stage: str, a) -> int:
    try:
        _stage_fn(stage, a)()
        return 0
    except SystemExit as e:
        return int(e.code or 1)
    except Exception as e:
        print(f"ERROR in stage '{stage}': {type(e).__name__}: {e}", file=sys.stderr)
        print("Fix the cause and run `corpus_manager.py resume` to continue.", file=sys.stderr)
        return 1


def cmd_resume(a) -> int:
    m = C.read_manifest()
    prof = getattr(a, "profile", None)
    if prof and m.get("profile") and prof != m.get("profile"):
        print(f"profile changed {m.get('profile')} -> {prof}: re-running collection (downloads are reused)")
        start = 0
    else:
        start = next((i for i, st in enumerate(C.STAGES)
                      if m["stages"].get(st, {}).get("status") != "completed"), len(C.STAGES))
    if start == len(C.STAGES):
        print("all stages completed; nothing to resume")
        return 0
    for st in C.STAGES[start:]:
        print(f"==> {st}")
        rc = run_stage(st, a)
        if rc:
            return rc
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    r = sub.add_parser("research")
    r.add_argument("--verify", action="store_true")
    for name in ["collect", "resume", "run-all", "split"]:
        p = sub.add_parser(name)
        p.add_argument("--profile", choices=["pilot", "production"])
    for name in ["clean", "filter", "deduplicate", "validate", "report"]:
        sub.add_parser(name)
    a = ap.parse_args()
    if a.cmd == "status":
        return cmd_status(a)
    if a.cmd == "research":
        import research_sources
        cat = research_sources.build(a.verify)
        C.atomic_write_json(research_sources.CATALOG_JSON, cat)
        C.atomic_write_text(research_sources.RESEARCH_MD, research_sources.write_markdown(cat))
        print(cat["classification_counts"])
        return 0
    if a.cmd == "resume":
        return cmd_resume(a)
    if a.cmd == "run-all":
        for st in C.STAGES:
            print(f"==> {st}")
            rc = run_stage(st, a)
            if rc:
                return rc
        return 0
    return run_stage(a.cmd, a)


if __name__ == "__main__":
    sys.exit(main())
