"""Collect Mongolian Wikipedia only (thin wrapper around the shared adapter).

Mongolian Wikipedia is taken from the pre-parsed Hugging Face export
``wikimedia/wikipedia`` (config ``20231101.mn``, 24,048 articles, 41.5 MB
parquet). We chose it over parsing the raw ``mnwiki-latest-pages-articles``
XML dump because the export already strips wikitext markup with the
Wikimedia-maintained parser; writing our own wikitext parser would add a
large, error-prone dependency (templates, infoboxes, tables) for a source
that is only one part of the corpus. Trade-off: the export is a Nov-2023
snapshot rather than the latest dump.

    python pipeline/pretraining/collect_wikipedia.py --profile pilot
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import collect_sources  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=["pilot", "production"])
    a = ap.parse_args()
    collect_sources.run(a.profile, only=["wikipedia_mn"])
