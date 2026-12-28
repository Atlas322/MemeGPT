"""Adapter for line-based text files pinned to a GitHub commit.

Used for Mozilla Common Voice Mongolian sentences (CC0 1.0), fetched through
the GitHub contents API at a fixed commit SHA so the bytes are reproducible
and SHA-256 verified. Each line is one human-written sentence collected
and reviewed by the Common Voice Sentence Collector community; each becomes
its own document (we never glue unrelated sentences together).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402


def _gh_raw(repo: str, path: str, ref: str) -> bytes:
    def call():
        r = subprocess.run(["gh", "api", "-H", "Accept: application/vnd.github.raw",
                            f"repos/{repo}/contents/{path}?ref={ref}"], capture_output=True, timeout=120)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.decode()[:300])
        return r.stdout
    return C.with_retries(call, f"gh api {repo}/{path}@{ref[:8]}")


def collect_github_lines(source: str, cfg: dict, prof: dict, conf: dict) -> dict:
    dest = C.DOWNLOAD_DIR / source / Path(cfg["path"]).name
    lic = C.DOWNLOAD_DIR / source / "LICENSE"
    if not dest.exists() or C.sha256_file(dest) != cfg["sha256"]:
        data = _gh_raw(cfg["repo"], cfg["path"], cfg["commit"])
        with C.atomic_path(dest) as tmp:
            tmp.write_bytes(data)
        if C.sha256_file(dest) != cfg["sha256"]:
            dest.unlink()
            raise RuntimeError(f"{source}: SHA-256 mismatch for pinned commit {cfg['commit']}")
    if not lic.exists():
        with C.atomic_path(lic) as tmp:
            tmp.write_bytes(_gh_raw(cfg["repo"], cfg["license_path"], cfg["commit"]))
    if "CC0 1.0" not in lic.read_text(encoding="utf-8")[:200]:
        raise RuntimeError(f"{source}: license file at {cfg['license_path']} is not CC0 1.0 — refusing")
    out_dir = C.RAW_DIR / source
    part = out_dir / "part-000-all.jsonl.gz"
    stats = {"lines": 0, "docs_written": 0, "empty_text": 0}
    if not part.exists():
        url = f"https://github.com/{cfg['repo']}/blob/{cfg['commit']}/{cfg['path']}"
        with C.JsonlWriter(part) as w:
            for i, line in enumerate(dest.read_text(encoding="utf-8").splitlines(), 1):
                stats["lines"] += 1
                if not line.strip():
                    stats["empty_text"] += 1
                    continue
                w.write({
                    "id": C.stable_doc_id(source, f"{cfg['commit']}:{i}"),
                    "text": line.strip(), "source": source, "source_url": f"{url}#L{i}",
                    "source_document_id": f"line:{i}", "license": cfg["license"],
                    "license_scope": cfg["license_scope"], "content_type": cfg["content_type"],
                    "title": None, "source_meta": {"repo": cfg["repo"], "commit": cfg["commit"], "line": i},
                })
                stats["docs_written"] += 1
    else:
        stats["docs_written"] = C.count_jsonl(part)
    return {"revision": cfg["commit"], "files": [{"path": cfg["path"], "sha256": cfg["sha256"]}],
            "parts": [str(part.relative_to(C.ROOT))], "filter_stats": stats}
