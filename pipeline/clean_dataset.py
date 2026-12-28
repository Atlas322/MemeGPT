
import json
import re
import math
import hashlib
import unicodedata

from pathlib import Path
from collections import Counter, defaultdict, deque


# ==========================================
# Configuration
# ==========================================

DATASET_DIR = Path(
    "data/external/imgflip/dataset/memes"
)

REGISTRY_PATH = Path(
    "templates/registry.json"
)

OUTPUT_DIR = Path("data/processed")

TARGET_SIZE = 10000

MIN_VIEWS = 100
MIN_VOTES = 1

MAX_CAPTION_LENGTH = 250
MAX_TOTAL_LENGTH = 600

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# Helpers
# ==========================================

def normalize_name(text):

    text = unicodedata.normalize(
        "NFKC", str(text)
    ).casefold()

    return re.sub(
        r"[^a-z0-9]",
        "",
        text
    )


def parse_number(value):

    if value is None:
        return 0

    value = str(value).replace(
        ",", ""
    ).strip()

    try:
        return max(0, int(value))

    except ValueError:
        return 0


def clean_caption(text):

    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize(
        "NFKC", text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    # Convert fully uppercase captions
    # into more readable text.

    if text.isupper():
        text = text.capitalize()

    return text


def canonical_text(text):

    text = text.casefold()

    text = re.sub(
        r"[^\w\s]",
        "",
        text
    )

    return " ".join(text.split())


def make_hash(captions):

    value = json.dumps(
        [
            canonical_text(c)
            for c in captions
        ],
        ensure_ascii=False
    )

    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def popularity_score(views, votes):

    vote_rate = (
        (votes + 5) / (views + 500)
    )

    return (
        0.35 * math.log1p(views)
        + 0.65 * math.log1p(votes)
        + 10 * vote_rate
    )


def valid_captions(captions):

    if not captions:
        return False

    combined = " ".join(captions)

    if len(combined) < 5:
        return False

    if len(combined) > MAX_TOTAL_LENGTH:
        return False

    if not any(c.isalpha() for c in combined):
        return False

    if any(
        len(c) > MAX_CAPTION_LENGTH
        for c in captions
    ):
        return False

    if re.search(
        r"https?://|www\.",
        combined,
        re.IGNORECASE
    ):
        return False

    if re.search(
        r"\b\S+@\S+\.\S+\b",
        combined
    ):
        return False

    if re.search(
        r"<(?:BOS|EOS)>",
        combined,
        re.IGNORECASE
    ):
        return False

    return True


# ==========================================
# Load template registry
# ==========================================

with REGISTRY_PATH.open(
    encoding="utf-8"
) as f:

    registry = json.load(f)


template_lookup = defaultdict(list)

for template in registry:

    key = normalize_name(
        template["name"]
    )

    template_lookup[key].append(
        template
    )


print("Registry templates:", len(registry))


# ==========================================
# Dataset processing
# ==========================================

stats = Counter()

best_by_hash = {}

unmatched_templates = []

matched_templates = set()

files = sorted(
    DATASET_DIR.glob("*.json")
)

if not files:

    raise RuntimeError(
        "No dataset files found"
    )

print("Dataset files:", len(files))


for path in files:

    key = normalize_name(path.stem)

    matches = template_lookup.get(
        key, []
    )

    if len(matches) != 1:

        unmatched_templates.append(
            path.stem
        )

        stats["unmatched_files"] += 1

        continue

    template = matches[0]

    template_id = str(
        template["template_id"]
    )

    matched_templates.add(
        template_id
    )

    expected_count = int(
        template["caption_count"]
    )

    with path.open(
        encoding="utf-8"
    ) as f:

        records = json.load(f)

    accepted = 0

    for record in records:

        stats["raw_records"] += 1

        metadata = (
            record.get("metadata") or {}
        )

        views = parse_number(
            metadata.get("views")
        )

        votes = parse_number(
            metadata.get("img-votes")
        )

        if (
            views < MIN_VIEWS
            or votes < MIN_VOTES
        ):

            stats["low_popularity"] += 1
            continue

        raw_boxes = record.get("boxes")

        if not isinstance(raw_boxes, list):

            stats["invalid_boxes"] += 1
            continue

        captions = [
            clean_caption(box)
            for box in raw_boxes
        ]

        if len(captions) != expected_count:

            stats["caption_count_mismatch"] += 1
            continue

        if not valid_captions(captions):

            stats["invalid_captions"] += 1
            continue

        score = popularity_score(
            views,
            votes
        )

        caption_hash = make_hash(
            captions
        )

        item = {
            "template_id": template_id,

            "template_name":
                template["name"],

            "language": "en",

            "captions": captions,

            "caption_count":
                len(captions),

            "views": views,

            "votes": votes,

            "vote_rate": round(
                votes / max(views, 1),
                6
            ),

            "popularity_score":
                round(score, 6),

            "source": "imgflip",

            "source_url":
                record.get("post"),

            "image_url":
                record.get("url"),

            "license": None,

            "caption_hash": caption_hash
        }

        previous = best_by_hash.get(
            caption_hash
        )

        if previous is not None:

            stats["duplicates"] += 1

            if (
                previous["popularity_score"]
                >= score
            ):
                continue

        best_by_hash[caption_hash] = item

        accepted += 1

    print(
        f"{path.stem:40s} "
        f"Raw: {len(records):6d} "
        f"Accepted: {accepted:6d}"
    )


# ==========================================
# Group by template
# ==========================================

groups = defaultdict(list)

for item in best_by_hash.values():

    groups[
        item["template_id"]
    ].append(item)


for items in groups.values():

    items.sort(
        key=lambda item:
            item["popularity_score"],
        reverse=True
    )


# ==========================================
# Balanced sampling
# ==========================================

selected = []

queues = {
    key: deque(items)
    for key, items in groups.items()
}

template_ids = sorted(queues)

while len(selected) < TARGET_SIZE:

    added = False

    for template_id in template_ids:

        if len(selected) >= TARGET_SIZE:
            break

        queue = queues[template_id]

        if queue:

            selected.append(
                queue.popleft()
            )

            added = True

    if not added:
        break


# ==========================================
# Final ranking
# ==========================================

selected.sort(
    key=lambda item:
        item["popularity_score"],
    reverse=True
)

for index, item in enumerate(
    selected, start=1
):

    item["id"] = (
        f"meme_{index:06d}"
    )


# ==========================================
# Save dataset
# ==========================================

output_path = (
    OUTPUT_DIR / "memes_en_10k.json"
)

with output_path.open(
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        selected,
        f,
        ensure_ascii=False,
        indent=2
    )


# ==========================================
# Distribution report
# ==========================================

distribution = Counter(
    item["template_name"]
    for item in selected
)

report = {
    "dataset_files": len(files),

    "matched_templates":
        len(matched_templates),

    "unmatched_templates":
        unmatched_templates,

    "clean_unique_records":
        len(best_by_hash),

    "selected_records":
        len(selected),

    "target_size":
        TARGET_SIZE,

    "filter_statistics":
        dict(stats),

    "template_distribution":
        dict(distribution)
}

report_path = (
    OUTPUT_DIR / "cleaning_report.json"
)

with report_path.open(
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        ensure_ascii=False,
        indent=2
    )


# ==========================================
# Print summary
# ==========================================

print("\n" + "=" * 50)
print("DATASET CLEANING REPORT")
print("=" * 50)

print("Dataset files:", len(files))

print(
    "Matched templates:",
    len(matched_templates)
)

print(
    "Unmatched templates:",
    len(unmatched_templates)
)

for key, value in stats.items():

    print(
        f"{key}: {value:,}"
    )

print(
    "Unique clean records:",
    f"{len(best_by_hash):,}"
)

print(
    "Selected memes:",
    f"{len(selected):,}"
)

print("\nTemplate distribution:")

for name, count in distribution.most_common():

    print(
        f"{name:40s} {count:5d}"
    )

print("\nDataset:", output_path)
print("Report:", report_path)

if len(selected) < TARGET_SIZE:

    print(
        "WARNING: Not enough valid records "
        "to reach target size."
    )

