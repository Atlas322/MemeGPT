"""Shared constants and helpers for the Mongolian localization pipeline.

No translation happens here. These helpers only load, validate, merge and
write files produced by localization workers.
"""

import contextlib
import fcntl
import json
import os
import re
import tempfile
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SOURCE_PATH = ROOT / "data/processed/memes_en_10k.json"
REGISTRY_PATH = ROOT / "templates/registry.json"

LOC_DIR = ROOT / "data/processed/localization"
INPUT_DIR = LOC_DIR / "inputs"
RAW_DIR = LOC_DIR / "raw"
BATCH_DIR = LOC_DIR / "batches"
MANIFEST_PATH = LOC_DIR / "manifest.json"
PROGRESS_PATH = LOC_DIR / "progress.json"
ERRORS_PATH = LOC_DIR / "errors.jsonl"
QUALITY_PATH = LOC_DIR / "quality_report.json"
PRECHECK_PATH = LOC_DIR / "precheck_rejections.json"
LOCK_PATH = LOC_DIR / ".manifest.lock"

BATCH_SIZE = 100
LOCALIZATION_MODEL = "claude"

TOPICS = [
    "programming", "technology", "gaming", "relationship", "salary",
    "student", "workplace", "family", "social_media", "movies", "politics",
    "daily_life", "health", "sports", "food", "money", "friendship", "other",
]

STYLES = [
    "sarcasm", "irony", "comparison", "dialogue", "pov", "relatable",
    "plot_twist", "wordplay", "absurd", "expectation_vs_reality",
    "exaggeration", "reaction", "self_deprecation", "satire", "other",
]

REJECTION_CODES = [
    "engagement_bait", "spam", "duplicate", "near_duplicate",
    "untranslatable_wordplay", "invalid_caption", "caption_count_mismatch",
    "private_information", "hateful_content", "low_quality", "other",
]

# Codes assigned deterministically by scripts, never by workers.
SCRIPT_ONLY_CODES = {"duplicate", "near_duplicate"}

LOCALIZATION_TYPES = ["faithful", "cultural_adaptation"]

SOURCE_FIELDS = [
    "template_id", "template_name", "language", "captions", "caption_count",
    "views", "votes", "vote_rate", "popularity_score", "source",
    "source_url", "image_url", "license", "caption_hash", "id",
]

CYRILLIC_RE = re.compile(r"[Ѐ-ӿ]")
LATIN_RE = re.compile(r"[A-Za-z]")


def batch_name(n):
    return f"batch_{int(n):04d}"


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def atomic_write_jsonl(path, records):
    atomic_write_text(
        path,
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
    )


def read_jsonl(path):
    """Return (records, errors). Malformed lines are reported, not raised."""
    records, errors = [], []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"{Path(path).name}:{lineno}: malformed JSON ({e.msg})")
                continue
            if not isinstance(obj, dict):
                errors.append(f"{Path(path).name}:{lineno}: line is not a JSON object")
                continue
            records.append(obj)
    return records, errors


@contextlib.contextmanager
def manifest_lock():
    LOC_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def load_source():
    records = load_json(SOURCE_PATH)
    return {r["id"]: r for r in records}, records


def load_registry():
    return {str(t["template_id"]): t for t in load_json(REGISTRY_PATH)}


def renderer_ready(template, caption_count):
    """True only if the image exists and annotated regions match the count."""
    if not template:
        return False
    local = template.get("local_path")
    if not local or not (ROOT / local).exists():
        return False
    regions = template.get("text_regions") or []
    return (
        bool(template.get("annotated"))
        and len(regions) == caption_count
        and int(template.get("caption_count", -1)) == caption_count
    )


def norm_caption_text(text):
    text = unicodedata.normalize("NFKC", text or "").casefold()
    text = re.sub(r"[^\w]+", " ", text)
    return " ".join(text.split())


def word_set(captions):
    return set(norm_caption_text(" ".join(captions)).split())


def jaccard(a, b):
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))
