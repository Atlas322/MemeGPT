"""Clean stage: Mongolian-aware, conservative text cleaning.

Two streaming passes per run:

1. **Boilerplate census** – count in how many *distinct documents* each
   (normalized) line occurs, across all sources. A line of >= N chars that
   appears in >= M documents is navigation/footer/share-button text
   ("Холбоотой мэдээ", "Манай сайт танд таалагдаж байвал LIKE хийгээрэй").
   Only 64-bit line hashes are kept, so memory is bounded.
2. **Clean + document filters** – normalize, strip artifacts and
   boilerplate, mask PII, then apply document-level quality rules. Every
   removed document is written with its rejection reason; code-heavy and
   PII-dense documents are *quarantined* (kept separately), not discarded.

What this stage deliberately does NOT do:
* remove English words, brand names, programming terms or Mongolian-English
  code-switching ("Bug-аа засах");
* rewrite informal Mongolian ("хахаха", "шүү дээ") or fix spelling;
* "repair" homoglyph-corrupted text (it is rejected instead – a repair
  would be a guess about the original text).
"""

from __future__ import annotations

import argparse
import html
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402

try:
    import xxhash

    def _h64(s: str) -> int:
        return xxhash.xxh64_intdigest(s.encode("utf-8"))
except ImportError:  # pragma: no cover
    import hashlib

    def _h64(s: str) -> int:
        return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big")


# ---------------------------------------------------------------- patterns
ZERO_WIDTH_RE = re.compile("[​‌‍⁠﻿­]")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
HTML_TAG_RE = re.compile(r"</?(?:[a-zA-Z][a-zA-Z0-9]{0,10})(?:\s[^<>]{0,300})?/?>")
HTML_ENTITY_RE = re.compile(r"&(?:[a-zA-Z]{2,8}|#\d{2,6}|#x[0-9a-fA-F]{2,5});")
URL_RE = re.compile(r"https?://[^\s<>\"'«»“”]+|www\.[^\s<>\"'«»“”]+")
TRACKING_PARAM_RE = re.compile(r"([?&])(utm_[a-z]+|fbclid|gclid|yclid|mc_eid|igshid|ref_src)=[^&#\s]*&?")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# Mongolian phone numbers: 8 digits starting 5-9, optional +976 prefix.
PHONE_RE = re.compile(r"(?<!\d)(?<!\d[.,])(?:\+?976[\s-]?)?[5-9]\d{3}[\s-]?\d{4}(?!\d|[.,]\d)")
# Mongolian civil registration number: 2 Cyrillic letters + 8 digits.
REGNUM_RE = re.compile(r"(?<![А-ЯЁӨҮа-яёөү])[А-ЯЁӨҮ]{2}\d{8}(?!\d)")
MOJIBAKE_RE = re.compile(r"(?:Ð[\u0080-¿]|Ñ[\u0080-¿]|Ã[\u0080-¿]|â€|Ó©|Ò¯)")
CYR_RE = re.compile(r"[Ѐ-ӿ]")
LAT_RE = re.compile(r"[A-Za-z]")
SAME_SYMBOL_RUN_RE = re.compile(r"([^\w\s])\1{3,}")
SAME_LETTER_RUN_RE = re.compile(r"([^\W\d_])\1{6,}")
MULTISPACE_RE = re.compile(r"[ \t  -   　]+")
LETTER_RE = re.compile(r"[^\W\d_]")
CODE_LINE_RE = re.compile(
    r"^\s*(?:def |class |import |from \S+ import|function\s*\(|var |let |const |public |private |"
    r"return\b|#include|<\?php|\$\w+\s*=|for\s*\(|if\s*\(|while\s*\(|}\s*else|SELECT |INSERT |"
    r"[{}]\s*$|//|/\*|\*/)")
CODE_SYMBOLS = set("{}[]();=<>$#\\|&^`")

BOILERPLATE_PATTERNS = re.compile(
    r"^(?:сэтгэгдэл(?: бичих| үлдээх)?|холбоотой мэдээ(?:лэл)?|санал болгох|дээшээ|share|tweet|"
    r"бүх эрх (?:хуулиар )?хамгаалагдсан.*|copyright.*|©.*|all rights reserved.*|"
    r"cookie.*|күүки.*|нууцлалын бодлого|privacy policy|"
    r"(?:манай )?(?:facebook|фэйсбүүк|twitter|instagram|youtube)[^.]{0,40}(?:хуудас|page|дагаарай|like).*|"
    r"read more|цааш унших|дэлгэрэнгүй(?: унших)?|илүү ихийг унших|"
    r"нийтэлсэн:?|\|?хүмүүс:\|?|эх сурвалж:.*|tags?:.*|шошго:.*|ангилал:.*|"
    r"өмнөх мэдээ|дараагийн мэдээ|бусад мэдээ|шинэ мэдээ|онцлох мэдээ|их уншсан|"
    r"манай сайт танд таалагдаж байвал.*)$",
    re.IGNORECASE)

SPAM_RE = re.compile(
    r"\b(?:casino|казино\w*|1xbet|melbet|bet365|stake\.com|слот\w*|slot machines?|viagra|cialis|"
    r"porn\w*|порно\w*|xxx|sex ?videos?|escort|эскорт\w*|onlyfans|бооцоо\w*|forex signals?)\b",
    re.IGNORECASE)
MT_ARTIFACT_RE = re.compile(r"\bXNUMX\b")
CF_EMAIL_RE = re.compile(r"\[email(?:&#160;|\s)?protected\]", re.IGNORECASE)
WORD_PART_SPLIT_RE = re.compile(r"[-'’]")
LEGACY_RE = re.compile(r"[vVєЄ]")

# Measured on production data (2026-12-25): Mongolian pages on these country/EU
# TLDs were almost all rock-crusher SEO spam or scraped copies on expired domains.
# .cn is NOT listed (mongol.cri.cn is human-written state-media Mongolian).
FOREIGN_SPAM_TLDS = {"pl", "de", "nl", "fr", "es", "it", "cz", "ro", "hu", "pt", "se", "dk", "fi", "gr", "be",
                     "at", "ch", "sk", "bg", "lt", "lv", "ee", "si", "hr", "tr", "ir", "vn", "th", "id", "br",
                     "ar", "mx", "cl", "co", "eu"}
EXTRA_BOILERPLATE_RE = re.compile(
    r"^(?:-?\s*[\d][\d,. ]*\s*(?:уншсан|үзсэн|үзэлт|views?|reads?)|"
    r"\d+\s+(?:years?|months?|weeks?|days?|hours?|minutes?|жил|сар|долоо хоног|өдөр|цаг|минут)\b.{0,30}өмнө|"
    r"\d{4}\s*©.*|email@example\.com)$", re.IGNORECASE)
WIKITABLE_LINE_RE = re.compile(r"^\s*(?:\{\||\|\}|\|-|\|\+|!|\|\s*(?:style|align|colspan|rowspan|width|class|bgcolor)\s*=)")
WIKI_ATTR_RE = re.compile(r'\b(?:style|align|colspan|rowspan|width|class|bgcolor)\s*=\s*"[^"]*"\s*\|?')
MT_HOST_ALLOWLIST = ("news.cn", "cri.cn", "usembassy.gov", "un.org", "unicef.org", "who.int", "undp.org",
                     "worldbank.org", "adb.org", "unesco.org")
GLUED_CAPS_RE = re.compile(r"([а-яёөү])([А-ЯЁӨҮ]{3,})")
LOWER_HOMOGLYPH = str.maketrans({"a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у"})
WORD_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
TEMPLATE_RESIDUE = [(re.compile(r"\(\s*[,;]\s*"), "("), (re.compile(r"\s*[,;]\s*\)"), ")"),
                    (re.compile(r"\s?\(\s*\)"), "")]

WIKI_TAIL_HEADINGS = {
    "эшлэл", "цахим холбоос", "холбоос", "лавлах холбоос", "гадаад холбоос", "гадны холбоос",
    "мөн үзэх", "эх сурвалж", "лавлах бичиг", "ном зүй", "зүүлт", "тайлбар", "ишлэл",
    "эх сурвалжууд", "нэмэлт холбоос", "цахим хуудас", "ашигласан материал", "үзэх",
}


def line_key(line: str) -> int:
    return _h64(C.normalize_for_hash(line))


# ---------------------------------------------------------------- helpers
def normalize_text(text: str) -> str:
    t = unicodedata.normalize("NFC", text)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = ZERO_WIDTH_RE.sub("", t)
    t = CONTROL_RE.sub("", t)
    # Unescape leftover HTML entities (&amp; &nbsp; &#1234;), then drop tags.
    if "&" in t and HTML_ENTITY_RE.search(t):
        t = html.unescape(t)
        t = unicodedata.normalize("NFC", t)
    if "<" in t:
        t = HTML_TAG_RE.sub(" ", t)
    return t


def strip_tracking(url_match: re.Match) -> str:
    u = url_match.group(0)
    if "?" in u or "&" in u:
        u2 = TRACKING_PARAM_RE.sub(r"\1", u)
        u2 = u2.rstrip("?&")
        return u2
    return u


def repair_isolated_homoglyphs(text: str) -> tuple[str, int]:
    """Map Latin a/c/e/o/p/x/y to Cyrillic inside otherwise-Cyrillic words.

    Only lowercase look-alikes are repaired: inside a Cyrillic word a Latin
    'a' can only stand for 'а', so the mapping is unambiguous. Uppercase H/T/M/B
    are ambiguous (case is lost) and are left alone; documents with many
    substitutions were already rejected as homoglyph_corruption.
    """
    n = 0

    def fix(m):
        nonlocal n
        w = m.group(0)
        lat = LAT_RE.findall(w)
        if not lat or len(CYR_RE.findall(w)) < max(1, len(lat)) or not set(lat) <= set("acepxy"):
            return w
        n += 1
        return w.translate(LOWER_HOMOGLYPH)

    return WORD_TOKEN_RE.sub(fix, text), n


def is_heading_like(line: str) -> bool:
    s = line.strip()
    return 0 < len(s) < 60 and not re.search(r"[.!?…:;»\"”)]$", s)


def tidy_wikipedia(lines: list[str], common: set | None = None) -> tuple[list[str], int]:
    """Drop trailing category lines and empty section headings (conservative).

    * Trailing block: only the short unpunctuated lines AFTER the last prose
      line, and only if that block has <= 15 lines (category links); longer
      trailing lists are content (filmographies, results) and are kept.
    * Empty heading: a short line with blank lines on both sides whose next
      non-blank line is another such heading or the end of the article. List
      items are not blank-separated, so list articles are untouched.
    """
    removed = 0
    prose = [i for i, l in enumerate(lines) if l.strip() and not is_heading_like(l)]
    if prose:
        last = prose[-1]
        tail = [i for i in range(last + 1, len(lines)) if lines[i].strip()]
        separated = last + 1 < len(lines) and not lines[last + 1].strip()
        introduces_list = lines[last].rstrip().endswith(":")
        if 0 < len(tail) <= 15 and separated and not introduces_list:
            if common is None:
                cut = tail
            else:
                # Category names recur across many articles ("Монголчууд",
                # "1927 онд төрсөн"); a sub-topic list item usually does not.
                cut = []
                for i in reversed(tail):
                    if line_key(lines[i].strip()) not in common:
                        break
                    cut.append(i)
            if cut:
                removed += len(cut)
                lines = lines[: min(cut)]

    def blank(i):
        return i < 0 or i >= len(lines) or not lines[i].strip()

    def isolated_heading(i):
        return lines[i].strip() and is_heading_like(lines[i]) and blank(i - 1) and blank(i + 1)

    out = []
    for i, l in enumerate(lines):
        if lines[i].strip() and isolated_heading(i):
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j >= len(lines) or isolated_heading(j):
                removed += 1
                continue
        out.append(l)
    return out, removed


LEGACY_MAP = str.maketrans({"v": "ү", "V": "Ү", "є": "ө", "Є": "Ө"})


def repair_legacy_v(text: str) -> tuple[str, int]:
    """Old Mongolian typing convention: Latin v/V for ү/Ү, Ukrainian є/Є for ө/Ө.

    Applied only inside words that also contain Cyrillic letters and no other
    Latin letters, where the convention is unambiguous
    ("хvvхэд" -> "хүүхэд", "ємнєх" -> "өмнөх").
    """
    n = 0

    def fix(m):
        nonlocal n
        w = m.group(0)
        if not LEGACY_RE.search(w):
            return w
        rest = w.replace("є", "").replace("Є", "").replace("v", "").replace("V", "")
        if not CYR_RE.search(rest) or LAT_RE.search(rest):
            return w
        n += 1
        return w.translate(LEGACY_MAP)

    return WORD_TOKEN_RE.sub(fix, text), n


def mask_pii(text: str) -> tuple[str, dict]:
    hits = {"email": 0, "phone": 0, "regnum": 0}

    def em(m):
        if m.group(0).lower() == "email@example.com":  # FineWeb-2's own anonymization
            return m.group(0)
        hits["email"] += 1
        return "email@example.com"

    def ph(m):
        hits["phone"] += 1
        return "[PHONE]"

    def rn(m):
        hits["regnum"] += 1
        return "[ID_NUMBER]"

    text = EMAIL_RE.sub(em, text)
    text = REGNUM_RE.sub(rn, text)  # before phones: УБ99112233 contains 8 digits
    text = PHONE_RE.sub(ph, text)
    return text, hits


def truncate_wiki_tail(lines: list[str]) -> tuple[list[str], bool]:
    """Cut 'References / External links' sections and trailing categories."""
    n = len(lines)
    for i, l in enumerate(lines):
        if i >= max(1, n // 3) and l.strip().rstrip(":").casefold() in WIKI_TAIL_HEADINGS:
            return lines[:i], True
    return lines, False


def _is_mixed(part: str) -> bool:
    return bool(CYR_RE.search(part) and LAT_RE.search(part))


def mixed_script_word_ratio(ws: list[str]) -> tuple[float, float]:
    """(homoglyph ratio, legacy v/є ratio) over words.

    Hyphen-joined code-switching ("SSD-ийн", "Bug-аа") is legitimate: each
    hyphen part is checked separately. A *part* mixing scripts ("MoHroл")
    is a homoglyph substitution. Words whose only Latin letters are v/V
    (used for ү) or that contain Ukrainian є (used for ө) follow an old
    Mongolian typing convention ("хvvхэд", "ємнє") and are counted apart.
    """
    if not ws:
        return 0.0, 0.0
    homo = legacy = 0
    for w in ws:
        parts = WORD_PART_SPLIT_RE.split(w)
        mixed_parts = [p for p in parts if _is_mixed(p)]
        if any("є" in p or "Є" in p for p in parts if CYR_RE.search(p)):
            legacy += 1
        elif mixed_parts:
            if all(set(LAT_RE.findall(p)) <= {"v", "V"} for p in mixed_parts):
                legacy += 1
            else:
                homo += 1
    return homo / len(ws), legacy / len(ws)


FOREIGN_MN_PATH_RE = re.compile(r"(?:^|/)mn(?:[-_][a-z]{2})?(?:/|$)", re.IGNORECASE)


def suspected_machine_translation(url: str | None) -> bool:
    """Foreign (non-.mn) site serving a /mn/ or mn.* localized copy.

    Typical for auto-translated product catalogues and content farms
    (mn.<factory>.com, <site>.com/mn/...). Wikimedia projects are excluded.
    Quarantined (kept for review), not deleted.
    """
    if not url:
        return False
    from urllib.parse import urlparse

    p = urlparse(url)
    host = (p.hostname or "").lower().removeprefix("www.")
    if any(host == a or host.endswith("." + a) for a in MT_HOST_ALLOWLIST):
        return False  # official human-translated services (from sample review)
    if not host or host.endswith(".mn") or "wikipedia.org" in host or "wikimedia.org" in host \
            or "wiktionary.org" in host or "wikisource.org" in host:
        return False
    return bool(host.startswith("mn.") or FOREIGN_MN_PATH_RE.search(p.path or "")
                or "lang=mn" in (p.query or "").lower() or "/language/mn" in (p.path or "").lower())


# ---------------------------------------------------------------- pass 1
def boilerplate_census(sources: dict[str, list[str]], min_chars: int) -> tuple[Counter, Counter]:
    """Count distinct documents per normalized line hash (all sources).

    Also counts short Wikipedia lines (category names) separately.
    """
    counts: Counter = Counter()
    wiki_short: Counter = Counter()
    for src, parts in sources.items():
        for d in C.iter_many_jsonl(C.ROOT / p for p in parts):
            seen, short = set(), set()
            for line in normalize_text(d["text"]).split("\n"):
                s = MULTISPACE_RE.sub(" ", line).strip()
                if len(s) >= min_chars:
                    seen.add(line_key(s))
                elif src == "wikipedia_mn" and len(s) >= 3:
                    short.add(line_key(s))
            counts.update(seen)
            wiki_short.update(short)
    return counts, wiki_short


# ---------------------------------------------------------------- pass 2
def clean_document(doc: dict, cfg: dict, boiler: set[int],
                   wiki_common: set | None = None) -> tuple[dict | None, str | None, dict]:
    """Return (cleaned_doc, rejection_reason, detail)."""
    detail: dict = {}
    text = normalize_text(doc["text"])
    text = URL_RE.sub(strip_tracking, text)

    raw_lines = text.split("\n")
    if doc["source"] == "wikipedia_mn":
        n_before = len(raw_lines)
        raw_lines = [l for l in raw_lines if not WIKITABLE_LINE_RE.match(l)]
        detail["wikitable_lines_removed"] = n_before - len(raw_lines)
        raw_lines = [WIKI_ATTR_RE.sub("", l) for l in raw_lines]
        raw_lines, cut = truncate_wiki_tail(raw_lines)
        detail["wiki_tail_removed"] = cut
        raw_lines = [l.strip() for l in raw_lines]
        raw_lines, n_tidy = tidy_wikipedia(raw_lines, wiki_common)
        detail["wiki_category_heading_lines_removed"] = n_tidy
    from urllib.parse import urlparse as _up
    host = (_up(doc.get("source_url") or "").hostname or "").lower().removeprefix("www.")

    out_lines: list[str] = []
    removed_boiler = removed_noletter = 0
    seen_lines: Counter = Counter()
    for line in raw_lines:
        s = MULTISPACE_RE.sub(" ", line).strip()
        if not s:
            out_lines.append("")  # paragraph boundary
            continue
        if not LETTER_RE.search(s):
            removed_noletter += 1
            continue
        if BOILERPLATE_PATTERNS.match(s) or EXTRA_BOILERPLATE_RE.match(s) or (host and s.lower() == host) \
                or (len(s) >= cfg["boilerplate_line_min_chars"]
                                             and line_key(s) in boiler):
            removed_boiler += 1
            continue
        s = SAME_SYMBOL_RUN_RE.sub(lambda m: m.group(1) * 3, s)  # "!!!!!!" -> "!!!"
        out_lines.append(s)
        if len(s) >= 30:  # short headings legitimately repeat
            seen_lines[s] += 1
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip()
    text = GLUED_CAPS_RE.sub(r"\1 \2", text)  # "байгуулнаОРОН НУТАГТ" (extraction glued a breadcrumb)
    if doc["source"] == "wikipedia_mn":
        for rx, sub in TEMPLATE_RESIDUE:  # "(, 1966" / "Сүрьеэ ()" left by template stripping
            text = rx.sub(sub, text)
    detail.update(boilerplate_lines_removed=removed_boiler, nonletter_lines_removed=removed_noletter)

    # ----- legacy v/є repair (before measuring corruption)
    text, n_legacy = repair_legacy_v(text)
    detail["legacy_words_repaired"] = n_legacy

    # ----- PII (Cloudflare "[email protected]" placeholders count as masked emails)
    text = CF_EMAIL_RE.sub("email@example.com", text)
    text, pii = mask_pii(text)
    detail["pii_masked"] = pii

    # ----- document-level measurements
    n_chars = len(text)
    ws = C.words(text)
    n_words = len(ws)
    letters = sum(1 for ch in text if ch.isalpha())
    digits = sum(1 for ch in text if ch.isdigit())
    nonspace = sum(1 for ch in text if not ch.isspace()) or 1
    symbols = nonspace - letters - digits
    lines = [l for l in text.split("\n") if l.strip()]
    dup_lines = sum(c - 1 for c in seen_lines.values() if c > 1)
    dup_line_chars = sum((c - 1) * len(l) for l, c in seen_lines.items() if c > 1)
    m = {
        "chars": n_chars, "words": n_words,
        "avg_word_len": (sum(map(len, ws)) / n_words) if n_words else 0.0,
        "symbol_ratio": symbols / nonspace, "digit_ratio": digits / nonspace,
        "urls_per_1k": 1000 * len(URL_RE.findall(text)) / max(n_chars, 1),
        "url_count": len(URL_RE.findall(text)),
        "url_char_frac": sum(len(u) for u in URL_RE.findall(text)) / max(n_chars, 1),
        "spam_distinct": len({x.casefold() for x in SPAM_RE.findall(text)}),
        "dup_line_frac": dup_lines / max(len(lines), 1),
        "dup_line_char_frac": dup_line_chars / max(n_chars, 1),
        "replacement_ratio": text.count("�") / max(n_chars, 1),
        "mojibake_hits": len(MOJIBAKE_RE.findall(text)),
        "mixed_script_word_ratio": mixed_script_word_ratio(ws)[0],
        "mixed_script_distinct": len({w for w in ws if any(_is_mixed(p) for p in WORD_PART_SPLIT_RE.split(w))}),
        "legacy_substitution_ratio": mixed_script_word_ratio(ws)[1],
        "mt_artifacts": len(MT_ARTIFACT_RE.findall(text)),
        "spam_hits": len(SPAM_RE.findall(text)),
        "letter_runs": len(SAME_LETTER_RUN_RE.findall(text)),
    }
    lw = [w.casefold() for w in ws if len(w) > 1 and not LAT_RE.match(w)]  # Latin taxa/names excluded
    if lw:
        cnt = Counter(lw)
        m["unique_word_ratio"] = len(cnt) / len(lw)
        m["top_word_frac"] = cnt.most_common(1)[0][1] / len(lw)
    else:
        m["unique_word_ratio"] = m["top_word_frac"] = 0.0
    code_sym = sum(1 for ch in text if ch in CODE_SYMBOLS) / nonspace
    code_lines = sum(1 for l in lines if CODE_LINE_RE.match(l)) / max(len(lines), 1)
    m["code_symbol_ratio"], m["code_line_frac"] = code_sym, code_lines
    detail["metrics"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}

    # ----- rules (order = most specific first)
    def rej(reason):
        return None, reason, detail

    if n_chars == 0:
        return rej("empty_after_cleaning")
    if m["replacement_ratio"] > cfg["max_replacement_char_ratio"] or m["mojibake_hits"] > cfg["max_mojibake_hits"]:
        return rej("malformed_unicode")
    if "\ufffd" in text:  # a few isolated decode artifacts: drop the U+FFFD characters only
        detail["replacement_chars_removed"] = text.count("\ufffd")
        text = text.replace("\ufffd", "")
        n_chars = len(text)
    if m["mixed_script_word_ratio"] > 0.02 and m["mixed_script_distinct"] >= 3:
        return rej("homoglyph_corruption")
    if doc.get("content_type") == "web_page" and doc["source"] != "wikipedia_mn" and "wikipedia.org" in host:
        return rej("wikipedia_mirror_in_web")
    if doc.get("content_type") == "web_page" and host.rsplit(".", 1)[-1] in FOREIGN_SPAM_TLDS:
        return rej("quarantine_foreign_tld_seo")
    if m["legacy_substitution_ratio"] > 0.02:
        return rej("legacy_v_for_ү_substitution")
    if m["mt_artifacts"]:
        return rej("machine_translation_artifact")
    if doc.get("content_type") == "web_page" and suspected_machine_translation(doc.get("source_url")):
        return rej("quarantine_suspected_machine_translation")
    if m["spam_hits"] >= cfg["spam_keyword_hits"] and (
            m["spam_distinct"] >= 2 or 1000 * m["spam_hits"] / max(n_words, 1) >= 2):
        return rej("spam_keywords")
    if code_sym > cfg["code_symbol_ratio"] and code_lines > cfg["code_line_fraction"]:
        return rej("quarantine_code_heavy")
    if sum(pii.values()) >= cfg["pii_quarantine_hits"] and 1000 * sum(pii.values()) / max(n_chars, 1) >= 2:
        return rej("quarantine_pii_dense")
    if n_chars < cfg["min_chars"] or n_words < cfg["min_words"]:
        return rej("too_short")
    if n_chars > cfg["max_chars"]:
        return rej("too_long")
    if n_words >= 20 and not (cfg["min_avg_word_len"] <= m["avg_word_len"] <= cfg["max_avg_word_len"]):
        return rej("abnormal_word_length")
    if m["symbol_ratio"] > cfg["max_symbol_ratio"]:
        return rej("symbol_heavy")
    if m["digit_ratio"] > cfg["max_digit_ratio"]:
        return rej("digit_heavy")
    if m["url_char_frac"] > cfg["max_url_char_fraction"] or (
            m["url_count"] >= cfg["max_url_count"] and m["url_char_frac"] > 0.08):
        return rej("url_heavy")
    if m["dup_line_frac"] > cfg["max_duplicate_line_fraction"] or m["dup_line_char_frac"] > cfg["max_duplicate_line_char_fraction"]:
        return rej("repeated_lines")
    if m["letter_runs"] > 5:
        return rej("character_repetition")
    top_limit = cfg["max_top_word_fraction"] if n_words >= 300 else 0.20
    if n_words >= 100 and (m["unique_word_ratio"] < cfg["min_unique_word_ratio"] or m["top_word_frac"] > top_limit):
        return rej("low_information")
    if n_words >= 20 and m["top_word_frac"] > 0.25:
        return rej("low_information")

    text, n_fix = repair_isolated_homoglyphs(text)
    detail["homoglyph_words_repaired"] = n_fix
    out = dict(doc)
    out["text"] = text
    out["character_count"] = n_chars
    out["word_count"] = n_words
    out["content_hash"] = C.content_hash(text)
    out["cleaning"] = {k: v for k, v in detail.items() if k != "metrics"}
    out["cleaning"]["code_symbol_ratio"] = round(code_sym, 4)
    return out, None, detail


def rejection_record(doc: dict, reason: str, detail: dict, stage: str, keep_text: bool) -> dict:
    r = {"id": doc["id"], "source": doc["source"], "source_url": doc.get("source_url"),
         "stage": stage, "reason": reason, "detail": detail,
         "raw_character_count": len(doc["text"]), "text_preview": doc["text"][:400]}
    if keep_text:
        r["text"] = doc["text"]
    return r


def run(profile: str | None = None) -> dict:
    conf = C.load_config()
    cfg = conf["cleaning"]
    man = C.read_manifest()
    if man["stages"].get("collect", {}).get("status") != "completed":
        raise RuntimeError("collect stage is not completed; run `corpus_manager.py collect` first.")
    sources = {s: man["sources"][s]["active_parts"] for s in conf["sources"]}
    C.mark_stage("clean", "running")
    try:
        print("[clean] pass 1: boilerplate line census", flush=True)
        counts, wiki_short = boilerplate_census(sources, cfg["boilerplate_line_min_chars"])
        wiki_common = {h for h, c in wiki_short.items() if c >= 3}
        boiler = {h for h, c in counts.items() if c >= cfg["boilerplate_line_min_docs"]}
        print(f"[clean] {len(counts)} distinct long lines, {len(boiler)} boilerplate lines "
              f"(>= {cfg['boilerplate_line_min_docs']} docs)", flush=True)
        del counts
        stats: dict = {}
        for src, parts in sources.items():
            scfg = {**cfg, **conf["sources"][src].get("cleaning_overrides", {})}
            s = {"input_docs": 0, "kept_docs": 0, "input_chars": 0, "kept_chars": 0,
                 "rejected": Counter(), "boilerplate_lines_removed": 0, "pii_masked": Counter(),
                 "wiki_tail_removed": 0}
            out_path = C.CLEANED_DIR / f"{src}.jsonl.gz"
            rej_path = C.REJECTED_DIR / "clean" / f"{src}.jsonl.gz"
            q_path = C.REJECTED_DIR / "quarantine" / f"{src}.jsonl.gz"
            with C.JsonlWriter(out_path) as w, C.JsonlWriter(rej_path) as rw, C.JsonlWriter(q_path) as qw:
                for d in C.iter_many_jsonl(C.ROOT / p for p in parts):
                    s["input_docs"] += 1
                    s["input_chars"] += len(d["text"])
                    cleaned, reason, detail = clean_document(d, scfg, boiler, wiki_common)
                    s["boilerplate_lines_removed"] += detail.get("boilerplate_lines_removed", 0)
                    s["wiki_tail_removed"] += int(detail.get("wiki_tail_removed", False))
                    for k, v in detail.get("pii_masked", {}).items():
                        s["pii_masked"][k] += v
                    if cleaned is None:
                        s["rejected"][reason] += 1
                        if reason.startswith("quarantine_"):
                            # quarantined docs keep their (PII-masked) text for later review
                            qd = dict(d)
                            qd["text"], _ = mask_pii(normalize_text(d["text"]))
                            qw.write(rejection_record(qd, reason, detail, "clean", keep_text=True))
                        else:
                            rw.write(rejection_record(d, reason, detail, "clean", keep_text=False))
                        continue
                    w.write(cleaned)
                    s["kept_docs"] += 1
                    s["kept_chars"] += cleaned["character_count"]
            s["rejected"] = dict(s["rejected"].most_common())
            s["pii_masked"] = dict(s["pii_masked"])
            # validate the output before declaring success
            n_out = C.count_jsonl(out_path)
            if n_out != s["kept_docs"]:
                raise RuntimeError(f"{out_path}: wrote {s['kept_docs']} docs but read back {n_out}")
            stats[src] = s
            print(f"[clean] {src}: kept {s['kept_docs']}/{s['input_docs']} docs; rejected {s['rejected']}",
                  flush=True)
    except BaseException as e:
        C.mark_stage("clean", "failed", error=f"{type(e).__name__}: {e}")
        raise
    C.atomic_write_json(C.REPORTS_DIR / "clean_stats.json", stats)
    C.mark_stage("clean", "completed", stats_file="data/pretraining/reports/clean_stats.json",
                 boilerplate_line_hashes=len(boiler),
                 outputs=[C.file_fingerprint(C.CLEANED_DIR / f"{s}.jsonl.gz") for s in sources])
    C.invalidate_after("clean")
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    run()
