"""Collect Mongolian documents from Hugging Face parquet datasets.

Two adapters:

* ``hf_parquet_full``      small files (e.g. Wikipedia, 41.5 MB) are downloaded
                           in full with a resumable, SHA-256-verified download,
                           then converted to raw JSONL.
* ``hf_parquet_rowgroups`` huge files (FineWeb-2 khk_Cyrl is 2.8 GB, HPLT 6.2 GB)
                           are *not* downloaded. Parquet stores data in
                           independent "row groups" (here ~1000 docs each),
                           and the file footer tells us their byte offsets, so
                           we fetch only the row groups we need with HTTP
                           Range requests. This is real streaming of a subset.

Resumability: each row group (or wiki shard) becomes one atomic file
``raw/<source>/part-<file#>-<rg#>.jsonl.gz``. A part that exists and is
recorded in the manifest is skipped, so re-running continues where it
stopped. Row groups are ranked with a seeded hash, so a larger profile is a
strict superset of a smaller one (pilot downloads are reused).

The dataset revision (git commit SHA) is resolved once and stored in the
manifest so later runs read exactly the same bytes.
"""

from __future__ import annotations

import fnmatch
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402

API = "https://huggingface.co/api/datasets"


def _session():
    import requests

    s = requests.Session()
    s.headers["User-Agent"] = "memegpt-corpus-builder/0.1 (research; non-commercial)"
    return s


def resolve_revision(source: str, repo: str) -> str:
    """Return the pinned commit SHA for ``repo`` (resolved once, then reused)."""
    m = C.read_manifest()
    pinned = m["sources"].get(source, {}).get("revision")
    if pinned:
        return pinned
    s = _session()
    info = C.with_retries(lambda: s.get(f"{API}/{repo}", timeout=60).json(), f"resolve {repo}")
    if info.get("gated"):
        raise RuntimeError(f"{repo} is gated ({info.get('gated')}); not collecting automatically.")
    sha = info["sha"]
    C.update_manifest(lambda mm: mm["sources"].setdefault(source, {}).update(
        {"repo": repo, "revision": sha, "revision_resolved_at": C.now_iso()}))
    return sha


def list_files(repo: str, revision: str, directory: str) -> list[dict]:
    s = _session()
    url = f"{API}/{repo}/tree/{revision}/{directory}"
    out = []
    while url:
        r = C.with_retries(lambda u=url: s.get(u, timeout=60), f"list {repo}/{directory}")
        r.raise_for_status()
        out += r.json()
        url = r.links.get("next", {}).get("url")
    return [x for x in out if x["type"] == "file"]


def source_files(source: str, cfg: dict, revision: str) -> list[dict]:
    """Files with size and LFS sha256 (used for checksum verification)."""
    if "files" in cfg:
        dirs = sorted({str(Path(f).parent) for f in cfg["files"]})
        listing = []
        for d in dirs:
            listing += list_files(cfg["repo"], revision, d)
        wanted = set(cfg["files"])
        files = [x for x in listing if x["path"] in wanted]
        missing = wanted - {x["path"] for x in files}
        if missing:
            raise RuntimeError(f"{source}: files not found in repo: {sorted(missing)}")
    else:
        files = [x for x in list_files(cfg["repo"], revision, cfg["files_glob_dir"])
                 if fnmatch.fnmatch(x["path"], "*.parquet")]
    files.sort(key=lambda x: x["path"])
    return [{"path": x["path"], "size": x.get("size"),
             "sha256": (x.get("lfs") or {}).get("oid")} for x in files]


def host_of(url: str | None) -> str | None:
    if not url:
        return None
    try:
        h = urlparse(url).hostname or ""
    except ValueError:
        return None
    return h.lower().removeprefix("www.")


def excluded_host(url: str | None, excluded: list[str]) -> bool:
    h = host_of(url)
    if not h:
        return False
    return any(h == e or h.endswith("." + e) for e in excluded)


# --------------------------------------------------------------------------
# Row -> raw document converters (source-specific metadata preserved)
# --------------------------------------------------------------------------

def convert_wikipedia(row: dict, cfg: dict) -> dict:
    return {
        "id": C.stable_doc_id("wikipedia_mn", row["id"]),
        "text": row["text"],
        "source": "wikipedia_mn",
        "source_url": row.get("url"),
        "source_document_id": row["id"],
        "license": cfg["license"],
        "license_scope": cfg["license_scope"],
        "content_type": cfg["content_type"],
        "title": row.get("title"),
        "source_meta": {"dataset": cfg["repo"], "dump": "20231101"},
    }


def convert_fineweb2(row: dict, cfg: dict) -> dict:
    return {
        "id": C.stable_doc_id("fineweb2_khk", row["id"]),
        "text": row["text"],
        "source": "fineweb2_khk",
        "source_url": row.get("url"),
        "source_document_id": row["id"],
        "license": cfg["license"],
        "license_scope": cfg["license_scope"],
        "content_type": cfg["content_type"],
        "title": None,
        "source_meta": {
            "dataset": cfg["repo"], "dump": row.get("dump"), "date": row.get("date"),
            "language": row.get("language"), "language_score": row.get("language_score"),
            "minhash_cluster_size": row.get("minhash_cluster_size"),
            "top_langs": row.get("top_langs"),
        },
    }


def convert_hplt(row: dict, cfg: dict) -> dict:
    ts = row.get("ts")
    return {
        "id": C.stable_doc_id("hplt2_khk", row["id"]),
        "text": row["text"],
        "source": "hplt2_khk",
        "source_url": row.get("u"),
        "source_document_id": row["id"],
        "license": cfg["license"],
        "license_scope": cfg["license_scope"],
        "content_type": cfg["content_type"],
        "title": None,
        "source_meta": {
            "dataset": cfg["repo"], "collection": row.get("collection"),
            "timestamp": ts.isoformat() if hasattr(ts, "isoformat") else (str(ts) if ts else None),
            "lang": row.get("lang"), "prob": row.get("prob"),
            "robotstxt": row.get("robotstxt"), "filter": row.get("filter"),
            "doc_scores": row.get("doc_scores"),
            "pii_spans": len(row.get("pii") or []),
        },
    }


CONVERTERS = {
    "wikipedia_mn": (convert_wikipedia, ["id", "url", "title", "text"]),
    "fineweb2_khk": (convert_fineweb2, ["id", "text", "url", "dump", "date", "language",
                                        "language_score", "minhash_cluster_size", "top_langs"]),
    "hplt2_khk": (convert_hplt, ["id", "u", "ts", "collection", "lang", "prob", "text",
                                 "robotstxt", "filter", "pii", "doc_scores"]),
}


def keep_row(source: str, doc: dict, excluded_hosts: list[str], stats: dict) -> bool:
    if not doc["text"] or not doc["text"].strip():
        stats["empty_text"] = stats.get("empty_text", 0) + 1
        return False
    if excluded_host(doc.get("source_url"), excluded_hosts):
        stats["excluded_host"] = stats.get("excluded_host", 0) + 1
        return False
    if source == "hplt2_khk":
        rob = (doc["source_meta"].get("robotstxt") or "").lower()
        if rob == "disallowed":
            stats["robotstxt_disallowed"] = stats.get("robotstxt_disallowed", 0) + 1
            return False
    return True


# --------------------------------------------------------------------------
# Adapters
# --------------------------------------------------------------------------

def collect_full(source: str, cfg: dict, prof: dict, conf: dict) -> dict:
    """Download a small parquet file fully (checksum-verified), sample docs."""
    import pyarrow.parquet as pq

    revision = resolve_revision(source, cfg["repo"])
    files = source_files(source, cfg, revision)
    out_dir = C.RAW_DIR / source
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = conf["seed"]
    max_docs = prof.get("max_docs")
    convert, cols = CONVERTERS[source]
    stats: dict = {}
    parts = []
    for fi, f in enumerate(files):
        url = f"https://huggingface.co/datasets/{cfg['repo']}/resolve/{revision}/{f['path']}"
        dest = C.DOWNLOAD_DIR / source / Path(f["path"]).name
        info = C.http_download(url, dest, expected_sha256=f["sha256"], expected_size=f["size"],
                               timeout=conf["network"]["timeout_s"])
        print(f"  {source}: {'cached' if info['skipped'] else 'downloaded'} {dest.name} "
              f"({dest.stat().st_size/1e6:.1f} MB, sha256 verified)", flush=True)
        part = out_dir / f"part-{fi:03d}-sample{max_docs or 'all'}.jsonl.gz"
        if part.exists():
            parts.append(part)
            continue
        pf = pq.ParquetFile(dest)
        ids = pf.read(columns=["id"]).column("id").to_pylist()
        ranked = sorted(ids, key=lambda i: C.seeded_unit(seed, f"{source}|{i}"))
        chosen = set(ranked[:max_docs]) if max_docs else set(ids)
        n_in = n_out = 0
        with C.JsonlWriter(part) as w:
            for rg in range(pf.num_row_groups):
                for row in pf.read_row_group(rg, columns=cols).to_pylist():
                    n_in += 1
                    if row["id"] not in chosen:
                        continue
                    doc = convert(row, cfg)
                    if keep_row(source, doc, conf["excluded_url_hosts"], stats):
                        w.write(doc)
                        n_out += 1
        stats["rows_in_file"] = stats.get("rows_in_file", 0) + n_in
        stats["docs_written"] = stats.get("docs_written", 0) + n_out
        parts.append(part)
        # Remove parts from other (smaller/larger) sample sizes so the raw
        # directory always reflects exactly the active profile.
    for old in out_dir.glob("part-*.jsonl.gz"):
        if old not in parts:
            old.unlink()
    return {"revision": revision, "files": files, "parts": [str(p.relative_to(C.ROOT)) for p in parts],
            "filter_stats": stats}


def ranked_row_groups(source: str, cfg: dict, files: list[dict], revision: str, seed: int) -> list[tuple]:
    """All (file_index, row_group) pairs, ranked by a seeded hash (cached)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    m = C.read_manifest()
    cache = m["sources"].get(source, {}).get("row_group_counts")
    if not cache:
        fs = HfFileSystem()
        cache = {}
        for f in files:
            p = f"datasets/{cfg['repo']}@{revision}/{f['path']}"
            def meta(p=p):
                with fs.open(p, "rb", block_size=1 << 20) as fh:
                    md = pq.ParquetFile(fh).metadata
                    return md.num_row_groups, md.num_rows
            n_rg, n_rows = C.with_retries(meta, f"parquet footer {f['path']}")
            cache[f["path"]] = {"row_groups": n_rg, "rows": n_rows}
        C.update_manifest(lambda mm: mm["sources"].setdefault(source, {}).update(
            {"row_group_counts": cache}))
    pairs = []
    for fi, f in enumerate(files):
        for rg in range(cache[f["path"]]["row_groups"]):
            pairs.append((fi, rg))
    pairs.sort(key=lambda t: C.seeded_unit(seed, f"{source}|{files[t[0]]['path']}|{t[1]}"))
    return pairs


def collect_rowgroups(source: str, cfg: dict, prof: dict, conf: dict) -> dict:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    revision = resolve_revision(source, cfg["repo"])
    files = source_files(source, cfg, revision)
    seed = conf["seed"]
    pairs = ranked_row_groups(source, cfg, files, revision, seed)
    want = pairs[: prof["row_groups"]]
    out_dir = C.RAW_DIR / source
    out_dir.mkdir(parents=True, exist_ok=True)
    convert, cols = CONVERTERS[source]
    fs = HfFileSystem()
    done = set(C.read_manifest()["sources"].get(source, {}).get("completed_parts", []))
    parts, stats = [], {}
    min_interval = conf["network"]["min_interval_s"]
    for k, (fi, rg) in enumerate(want, 1):
        f = files[fi]
        part = out_dir / f"part-{fi:03d}-rg{rg:05d}.jsonl.gz"
        rel = str(part.relative_to(C.ROOT))
        parts.append(part)
        if part.exists() and rel in done:
            continue
        C.ensure_disk_space(50_000_000, conf["min_free_disk_gb"])
        p = f"datasets/{cfg['repo']}@{revision}/{f['path']}"

        def fetch(p=p, rg=rg):
            with fs.open(p, "rb", block_size=4 << 20) as fh:
                return pq.ParquetFile(fh).read_row_group(rg, columns=cols).to_pylist()

        t0 = time.time()
        rows = C.with_retries(fetch, f"{source} rg {rg}", attempts=conf["network"]["retries"])
        local = {}
        with C.JsonlWriter(part) as w:
            for row in rows:
                doc = convert(row, cfg)
                if keep_row(source, doc, conf["excluded_url_hosts"], local):
                    w.write(doc)
                    local["docs_written"] = local.get("docs_written", 0) + 1
        local["rows_read"] = len(rows)
        for key, v in local.items():
            stats[key] = stats.get(key, 0) + v
        C.update_manifest(lambda mm, rel=rel, local=local: (
            mm["sources"].setdefault(source, {}).setdefault("completed_parts", []).append(rel)
            if rel not in mm["sources"][source].get("completed_parts", []) else None,
            mm["sources"][source].setdefault("part_stats", {}).__setitem__(rel, local)))
        print(f"  {source}: [{k}/{len(want)}] {part.name} rows={len(rows)} kept={local.get('docs_written', 0)} "
              f"({time.time()-t0:.1f}s)", flush=True)
        time.sleep(min_interval)
    # Aggregate stats over all wanted parts (including ones from earlier runs).
    ps = C.read_manifest()["sources"][source].get("part_stats", {})
    agg: dict = {}
    for p in parts:
        for key, v in ps.get(str(p.relative_to(C.ROOT)), {}).items():
            agg[key] = agg.get(key, 0) + v
    # Parts beyond the active profile are kept on disk (cheap, reusable) but
    # are not part of this profile's corpus.
    return {"revision": revision, "files": [files[i] for i in sorted({fi for fi, _ in want})],
            "parts": [str(p.relative_to(C.ROOT)) for p in parts], "filter_stats": agg}


from collect_text import collect_github_lines  # noqa: E402

ADAPTERS = {"hf_parquet_full": collect_full, "hf_parquet_rowgroups": collect_rowgroups,
            "github_text_lines": collect_github_lines}


def collect_source(source: str, conf: dict, profile: str) -> dict:
    cfg = conf["sources"][source]
    prof = conf["profiles"][profile][source]
    print(f"[collect] {source} ({cfg['adapter']}, profile={profile}: {prof})", flush=True)
    return ADAPTERS[cfg["adapter"]](source, cfg, prof, conf)
