"""Shared helpers for the MemeGPT v3 Mongolian pretraining corpus pipeline.

Design principles
-----------------
* Streaming everywhere: documents are read and written one at a time
  through gzip-compressed JSONL, so memory stays bounded.
* Atomic writes: every output is written to a temporary file in the same
  directory and renamed into place only after it is complete. An
  interrupted run therefore never leaves a half-written file that looks
  finished.
* Determinism: document IDs, sampling and split assignment are derived
  from content / source identifiers and a fixed seed, never from wall
  clock time or Python's randomized ``hash()``.
* Nothing here generates, translates or rewrites text with a model.
"""

from __future__ import annotations

import contextlib
import fcntl
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

ROOT = Path(__file__).resolve().parents[2]
PIPELINE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PIPELINE_DIR / "config.json"

PT_DIR = ROOT / "data/pretraining"
RAW_DIR = PT_DIR / "raw"
CLEANED_DIR = PT_DIR / "cleaned"
FILTERED_DIR = PT_DIR / "filtered"
REJECTED_DIR = PT_DIR / "rejected"
DEDUP_DIR = PT_DIR / "deduplicated"
SPLITS_DIR = PT_DIR / "splits"
MANIFEST_DIR = PT_DIR / "manifests"
CHECKPOINT_DIR = PT_DIR / "checkpoints"
REPORTS_DIR = PT_DIR / "reports"
TOOLS_DIR = PT_DIR / "tools"
DOWNLOAD_DIR = PT_DIR / "downloads"

MANIFEST_PATH = MANIFEST_DIR / "pipeline_manifest.json"
REF_TOKENIZER_PATH = ROOT / "tokenizers/memegpt_mn_bpe.model"
LID_MODEL_PATH = TOOLS_DIR / "lid.176.ftz"

MEME_HELDOUT_PATHS = [
    ROOT / "data/processed/val.jsonl",
    ROOT / "data/processed/test.jsonl",
]
MEME_TRAIN_PATH = ROOT / "data/processed/train.jsonl"

STAGES = ["collect", "clean", "filter", "deduplicate", "split", "validate", "report"]


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# --------------------------------------------------------------------------
# Atomic file IO
# --------------------------------------------------------------------------

@contextlib.contextmanager
def atomic_path(path: Path):
    """Yield a temporary path; rename it to ``path`` only on success."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        yield Path(tmp)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def atomic_write_text(path: Path, text: str) -> None:
    with atomic_path(path) as tmp:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def load_json(path: Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _open_read(path: Path):
    path = Path(path)
    if path.suffix == ".gz":
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8")
    return open(path, encoding="utf-8")


def iter_jsonl(path: Path) -> Iterator[dict]:
    """Stream records from a .jsonl or .jsonl.gz file."""
    with _open_read(path) as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {e}") from e


def iter_many_jsonl(paths: Iterable[Path]) -> Iterator[dict]:
    for p in paths:
        yield from iter_jsonl(p)


class JsonlWriter:
    """Atomic streaming JSONL writer (gzip if the name ends with .gz).

    Usage::

        with JsonlWriter(path) as w:
            w.write(record)

    The file only appears at ``path`` after the ``with`` block exits
    without an exception.
    """

    def __init__(self, path: Path, compresslevel: int = 6):
        self.path = Path(path)
        self.compresslevel = compresslevel
        self.count = 0

    def __enter__(self):
        self._ctx = atomic_path(self.path)
        self._tmp = self._ctx.__enter__()
        if self.path.suffix == ".gz":
            # mtime=0 keeps gzip output byte-identical across runs.
            raw = open(self._tmp, "wb")
            self._raw = raw
            gz = gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=self.compresslevel, mtime=0)
            self._gz = gz
            self._f = io.TextIOWrapper(gz, encoding="utf-8")
        else:
            self._raw = None
            self._gz = None
            self._f = open(self._tmp, "w", encoding="utf-8")
        return self

    def write(self, record: dict) -> None:
        self._f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.count += 1

    def __exit__(self, exc_type, exc, tb):
        try:
            self._f.flush()
            self._f.close()
            if self._raw is not None:
                self._raw.close()
        finally:
            return self._ctx.__exit__(exc_type, exc, tb)


def count_jsonl(path: Path) -> int:
    n = 0
    with _open_read(path) as f:
        for line in f:
            if line.strip():
                n += 1
    return n


# --------------------------------------------------------------------------
# Hashing / IDs
# --------------------------------------------------------------------------

def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha1_hex(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def stable_doc_id(source: str, source_document_id: str) -> str:
    """Deterministic document ID derived from source and source-side ID."""
    return f"{source}-{sha1_hex(f'{source}|{source_document_id}')[:16]}"


_NORM_STRIP_RE = re.compile(r"[\W_]+", re.UNICODE)


def normalize_for_hash(text: str) -> str:
    """Normalization used for *exact* duplicate detection.

    NFC + casefold + drop punctuation/whitespace differences. Two texts
    that differ only in spacing, punctuation or case collide on purpose.
    """
    t = unicodedata.normalize("NFC", text).casefold()
    return _NORM_STRIP_RE.sub(" ", t).strip()


def content_hash(text: str) -> str:
    return hashlib.sha256(normalize_for_hash(text).encode("utf-8")).hexdigest()


def seeded_unit(seed: int, key: str) -> float:
    """Deterministic pseudo-random number in [0, 1) for ``key``."""
    h = hashlib.sha256(f"{seed}|{key}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2**64


# --------------------------------------------------------------------------
# Text statistics
# --------------------------------------------------------------------------

WORD_RE = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*", re.UNICODE)


def words(text: str) -> list[str]:
    return WORD_RE.findall(text)


def word_count(text: str) -> int:
    return len(WORD_RE.findall(text))


# --------------------------------------------------------------------------
# Reference tokenizer (temporary: MemeGPT v2 SentencePiece model)
# --------------------------------------------------------------------------

_SP = None


def ref_tokenizer():
    global _SP
    if _SP is None:
        import sentencepiece as spm

        if not REF_TOKENIZER_PATH.exists():
            raise FileNotFoundError(f"Reference tokenizer missing: {REF_TOKENIZER_PATH}")
        _SP = spm.SentencePieceProcessor(model_file=str(REF_TOKENIZER_PATH))
    return _SP


def count_ref_tokens(texts: list[str]) -> list[int]:
    """Token counts under the *existing* v2 tokenizer (read-only use)."""
    if not texts:
        return []
    sp = ref_tokenizer()
    return [len(ids) for ids in sp.encode(texts)]


# --------------------------------------------------------------------------
# Disk / network
# --------------------------------------------------------------------------

def disk_free_bytes(path: Path = ROOT) -> int:
    return shutil.disk_usage(path).free


def ensure_disk_space(required_bytes: int, min_free_gb: float) -> None:
    free = disk_free_bytes()
    need = required_bytes + int(min_free_gb * 1e9)
    if free < need:
        raise RuntimeError(
            f"Insufficient disk space: free={free/1e9:.2f} GB, need {required_bytes/1e9:.2f} GB "
            f"+ safety margin {min_free_gb} GB. Free space or lower the collection profile."
        )


def dir_size_bytes(path: Path) -> int:
    total = 0
    for p in Path(path).rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def with_retries(fn: Callable[[], Any], what: str, attempts: int = 6,
                 base_delay: float = 2.0, max_delay: float = 60.0) -> Any:
    """Run ``fn`` with exponential backoff on any exception."""
    last = None
    for i in range(attempts):
        try:
            return fn()
        except KeyboardInterrupt:
            raise
        except Exception as e:  # network errors, timeouts, 5xx...
            last = e
            if i == attempts - 1:
                break
            delay = min(max_delay, base_delay * (2 ** i))
            print(f"  [retry {i+1}/{attempts-1}] {what}: {type(e).__name__}: {e} -> sleep {delay:.0f}s",
                  flush=True)
            time.sleep(delay)
    raise RuntimeError(f"{what} failed after {attempts} attempts: {last}") from last


def http_download(url: str, dest: Path, expected_sha256: str | None = None,
                  expected_size: int | None = None, timeout: int = 60,
                  user_agent: str = "memegpt-corpus-builder/0.1 (research; non-commercial)") -> dict:
    """Resumable streaming download with retries and checksum verification.

    A partial download is kept at ``dest.part`` and resumed with an HTTP
    Range request. ``dest`` only appears once the size/checksum match.
    Idempotent: if ``dest`` already exists and matches, nothing is fetched.
    """
    import requests

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if expected_sha256 is None or sha256_file(dest) == expected_sha256:
            return {"path": str(dest), "skipped": True, "bytes": dest.stat().st_size}
        print(f"  checksum mismatch for existing {dest.name}; re-downloading", flush=True)
        dest.unlink()

    if expected_size:
        ensure_disk_space(expected_size, min_free_gb=1.0)
    part = dest.with_name(dest.name + ".part")

    def attempt():
        have = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": user_agent}
        if have:
            headers["Range"] = f"bytes={have}-"
        with requests.get(url, headers=headers, stream=True, timeout=timeout, allow_redirects=True) as r:
            if have and r.status_code == 200:
                have = 0  # server ignored Range: restart
                mode = "wb"
            elif r.status_code in (200, 206):
                mode = "ab" if have else "wb"
            elif r.status_code == 416:
                return  # already complete
            else:
                r.raise_for_status()
                raise RuntimeError(f"HTTP {r.status_code}")
            total = expected_size or (int(r.headers.get("Content-Length", 0)) + have)
            done = have
            last_print = time.time()
            with open(part, mode) as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if time.time() - last_print > 5:
                        pct = 100 * done / total if total else 0
                        print(f"  {dest.name}: {done/1e6:.1f}/{total/1e6:.1f} MB ({pct:.0f}%)", flush=True)
                        last_print = time.time()

    with_retries(attempt, f"download {url}")
    size = part.stat().st_size
    if expected_size is not None and size != expected_size:
        raise RuntimeError(f"Size mismatch for {url}: got {size}, expected {expected_size}")
    digest = sha256_file(part)
    if expected_sha256 is not None and digest != expected_sha256:
        part.unlink()
        raise RuntimeError(f"SHA-256 mismatch for {url}: got {digest}, expected {expected_sha256}")
    os.replace(part, dest)
    return {"path": str(dest), "skipped": False, "bytes": size, "sha256": digest}


# --------------------------------------------------------------------------
# Manifest (stage + source progress), protected by a file lock
# --------------------------------------------------------------------------

@contextlib.contextmanager
def manifest_lock():
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_DIR / ".lock", "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def _empty_manifest() -> dict:
    return {"version": 1, "profile": None, "stages": {}, "sources": {}}


def read_manifest() -> dict:
    return load_json(MANIFEST_PATH, default=_empty_manifest())


def update_manifest(mutator: Callable[[dict], None]) -> dict:
    with manifest_lock():
        m = read_manifest()
        mutator(m)
        atomic_write_json(MANIFEST_PATH, m)
        return m


def mark_stage(stage: str, status: str, **info) -> None:
    def mut(m):
        s = m["stages"].setdefault(stage, {})
        s["status"] = status
        s["updated_at"] = now_iso()
        if status in ("running", "completed"):
            s.pop("stale_reason", None)
        if status == "running":
            s["started_at"] = s["updated_at"]
            s.pop("error", None)
        if status == "completed":
            s["completed_at"] = s["updated_at"]
        s.update(info)
    update_manifest(mut)


def invalidate_after(stage: str) -> None:
    """When a stage re-runs, every later stage becomes stale."""
    idx = STAGES.index(stage)
    later = STAGES[idx + 1:]

    def mut(m):
        for st in later:
            if st in m["stages"] and m["stages"][st].get("status") == "completed":
                m["stages"][st]["status"] = "stale"
                m["stages"][st]["stale_reason"] = f"upstream stage '{stage}' re-ran at {now_iso()}"
    update_manifest(mut)


def stage_completed(stage: str) -> bool:
    return read_manifest()["stages"].get(stage, {}).get("status") == "completed"


def file_fingerprint(path: Path) -> dict:
    path = Path(path)
    return {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
            "sha256": sha256_file(path)}
