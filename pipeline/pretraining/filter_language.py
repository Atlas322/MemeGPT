"""Filter stage: document-level Mongolian (Cyrillic) language identification.

Why not just "share of Cyrillic letters"? Russian, Kazakh, Kyrgyz, Buryat,
Kalmyk and Tuvan are all written in Cyrillic, and Kyrgyz/Buryat even share
the letters Ө and Ү with Mongolian. So we combine independent signals:

1. Script statistics   – share of Cyrillic among all letters (English
                          code-switching keeps this below 1.0, that's fine).
2. Foreign letters     – Ә Ғ Қ Ң Ұ Һ І Ў Ӣ Ӯ do not occur in standard Khalkha
                          Mongolian; a measurable share points to Kazakh,
                          Kyrgyz, Buryat, Tajik, ... Ukrainian/Belarusian є ї ґ ў.
3. Function words      – share of tokens that are Mongolian function words
                          (нь, бол, байна, гэж, ...) vs. Russian ones
                          (и, в, не, на, что, ...). This is the strongest
                          signal for Mongolian vs. Russian.
4. fastText lid.176    – a pretrained *language-ID classifier* (not a
                          language model; CC BY-SA 3.0, supports 'mn', 'ru',
                          'kk', 'ky', 'bxr', 'xal', 'tyv', ...). Verified in
                          this project to misclassify short code-switched
                          Mongolian ("Bug-аа засах гэтэл..." -> 'sah'), so
                          strong function-word evidence may override it.
5. Paragraph check     – share of long paragraphs confidently classified as
                          another language (mixed-language documents).

Ө/Ү are *not* required: plenty of correct Mongolian sentences have neither.
All thresholds live in config.json -> language.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402
from annotate import MN_FUNCTION_WORDS, RU_FUNCTION_WORDS, annotate  # noqa: E402

FOREIGN_CYR = set("әғқңұһіўӣӯєїґҙҫҡҗҷӑӗӳӹ" + "ӘҒҚҢҰҺІЎӢӮЄЇҐҘҪҠҖҶӐӖӲӸ")
MN_SPECIFIC = set("өүӨҮ")
CYR_RE = re.compile(r"[Ѐ-ӿ]")
# Mongolian case/verb suffixes (agglutinative morphology). Russian words almost
# never end like this, so the share of such words is a grammar signal that does
# not depend on a function-word list.
MN_SUFFIX_RE = re.compile(r"(?:ын|ийн|ний|гийн|аас|ээс|оос|өөс|гаас|гээс|тай|тэй|той|аар|ээр|оор|өөр|"
                          r"руу|рүү|жээ|чээ|лаа|лээ|лоо|лөө|сан|сэн|сон|сөн|даг|дэг|дог|дөг|ах|эх|ох|өх|"
                          r"аа|ээ|оо|өө|уу|үү)$")

_FT = None


def fasttext_model():
    global _FT
    if _FT is None:
        import fasttext

        if not C.LID_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"{C.LID_MODEL_PATH} missing. Download: curl -L -o {C.LID_MODEL_PATH} "
                "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz")
        fasttext.FastText.eprint = lambda *a, **k: None  # silence load warning
        _FT = fasttext.load_model(str(C.LID_MODEL_PATH))
        if "__label__mn" not in _FT.get_labels():
            raise RuntimeError("LID model does not support Mongolian ('mn')")
    return _FT


def ft_predict(text: str, k: int = 3) -> list[tuple[str, float]]:
    m = fasttext_model()
    # Public API; the fasttext-numpy2-wheel build is NumPy-2 compatible.
    labels, probs = m.predict(text.replace("\n", " "), k=k)
    return [(l.replace("__label__", ""), float(p)) for l, p in zip(labels, probs)]


def language_signals(text: str) -> dict:
    letters = [ch for ch in text if ch.isalpha()]
    n_letters = max(len(letters), 1)
    cyr = sum(1 for ch in letters if CYR_RE.match(ch))
    foreign = sum(1 for ch in letters if ch in FOREIGN_CYR)
    mn_spec = sum(1 for ch in letters if ch in MN_SPECIFIC)
    lw = [w.casefold() for w in C.words(text)]
    n_words = max(len(lw), 1)
    mn_fw = sum(1 for w in lw if w in MN_FUNCTION_WORDS)
    ru_fw = sum(1 for w in lw if w in RU_FUNCTION_WORDS)
    cyr_words = [w for w in lw if len(w) >= 3 and CYR_RE.match(w)]
    mn_suffix = sum(1 for w in cyr_words if MN_SUFFIX_RE.search(w)) / max(len(cyr_words), 1)
    sample = text[:3000]
    ft = ft_predict(sample)
    return {
        "cyrillic_letter_ratio": round(cyr / n_letters, 4),
        "foreign_cyrillic_ratio": round(foreign / max(cyr, 1), 5),
        "mn_specific_letter_ratio": round(mn_spec / max(cyr, 1), 4),
        "mn_function_word_ratio": round(mn_fw / n_words, 4),
        "ru_function_word_ratio": round(ru_fw / n_words, 4),
        "mn_suffix_ratio": round(mn_suffix, 4),
        "fasttext_top": ft[0][0], "fasttext_top_prob": round(ft[0][1], 4),
        "fasttext_mn_prob": round(next((p for l, p in ft if l == "mn"), 0.0), 4),
    }


def foreign_lines(text: str) -> tuple[set, int, Counter]:
    """Indices of long lines confidently in another language.

    A line counts as foreign only if fastText is confident (>= 0.8) AND it has
    no Mongolian grammar evidence: few Mongolian function words and no Ө/Ү
    (Russian has neither letter). Lists of Soviet/foreign names written in
    Mongolian therefore stay Mongolian.
    """
    lines = text.split("\n")
    long_total, bad, langs = 0, set(), Counter()
    for i, p in enumerate(lines):
        if len(p) < 120:
            continue
        long_total += len(p)
        (lab, prob), *_ = ft_predict(p, k=1)
        if lab != "mn" and prob >= 0.80:
            lw = [w.casefold() for w in C.words(p)]
            mn_fw = sum(1 for w in lw if w in MN_FUNCTION_WORDS) / max(len(lw), 1)
            cyr = [ch for ch in p if CYR_RE.match(ch)]
            spec = sum(1 for ch in cyr if ch in MN_SPECIFIC) / max(len(cyr), 1)
            if mn_fw < 0.05 and spec < 0.01:
                bad.add(i)
                langs[lab] += 1
    return bad, long_total, langs


def paragraph_foreign_fraction(text: str) -> tuple[float, Counter]:
    """Share of characters (in long lines) confidently non-Mongolian."""
    bad, total, langs = foreign_lines(text)
    if not total:
        return 0.0, langs
    lines = text.split("\n")
    return sum(len(lines[i]) for i in bad) / total, langs


def decide(sig: dict, foreign_frac: float, cfg: dict) -> tuple[bool, str, str]:
    """Return (is_mongolian, detected_language, reason)."""
    ft_lab = sig["fasttext_top"]
    cyr = sig["cyrillic_letter_ratio"]
    mn_fw = sig["mn_function_word_ratio"]
    ru_fw = sig["ru_function_word_ratio"]
    if cyr < cfg["hard_min_cyrillic_letter_ratio"]:
        return False, ft_lab if ft_lab != "mn" else "mixed_latin", "low_cyrillic_ratio"
    if sig["foreign_cyrillic_ratio"] > 0.01:
        lab = ft_lab if ft_lab != "mn" else "other_cyrillic"
        return False, lab, "non_mongolian_cyrillic_letters"
    if ru_fw > cfg["max_ru_function_word_ratio"] and ru_fw > mn_fw:
        return False, "ru", "russian_function_words"
    if foreign_frac > cfg["max_paragraph_foreign_fraction"]:
        return False, "mixed", "mixed_language_document"

    suffix_ok = sig.get("mn_suffix_ratio", 0.0) >= cfg["min_mn_suffix_ratio"]
    ft_ok = sig["fasttext_mn_prob"] >= cfg["fasttext_min_mn_prob"]
    ft_strong = sig["fasttext_mn_prob"] >= cfg["fasttext_strong_mn_prob"]
    lexical = mn_fw >= cfg["min_mn_function_word_ratio"]
    # Ө/Ү never occur in Russian; with no Kazakh/Kyrgyz/Buryat letters and few
    # Russian function words they are strong evidence for Mongolian even when
    # fastText (confused by name-heavy text) votes 'ru'.
    script_mn = (sig["mn_specific_letter_ratio"] >= cfg["min_mn_specific_letter_ratio"]
                 and ru_fw <= cfg["max_ru_function_word_ratio_for_script_override"])

    if cyr < cfg["min_cyrillic_letter_ratio"]:
        # Many Latin names/terms: require both the classifier and grammar.
        if ft_ok and lexical:
            return True, "mn", "accepted_heavy_latin"
        return False, ft_lab if ft_lab != "mn" else "mixed_latin", "low_cyrillic_ratio"
    if ft_ok and lexical:
        return True, "mn", "accepted_fasttext_and_lexical"
    if mn_fw >= cfg["min_mn_function_word_ratio_formal"] and (ft_strong or (ft_ok and script_mn)):
        # Formal/headline style Mongolian has few function words.
        return True, "mn", "accepted_fasttext_formal"
    if mn_fw >= cfg["strong_mn_function_word_ratio"] and ru_fw <= cfg["max_ru_function_word_ratio_for_script_override"]:
        # Dense Mongolian grammar words (юм, бэ, би, гэж, ...) are decisive for
        # short sentences where fastText is unreliable (verified on Common Voice).
        return True, "mn", "accepted_lexical_strong"
    if sig["fasttext_mn_prob"] >= cfg["fasttext_strong_mn_prob"] and script_mn:
        # Formal/list Mongolian (results tables, disambiguation pages) with Ө/Ү.
        return True, "mn", "accepted_fasttext_script"
    if suffix_ok and (script_mn or ft_ok) and ru_fw <= cfg["max_ru_function_word_ratio_for_script_override"]:
        return True, "mn", "accepted_morphology"
    if lexical and script_mn:
        return True, "mn", "accepted_lexical_script_override"
    if not lexical:
        return False, ft_lab if ft_lab != "mn" else "mn_low_confidence", "few_mongolian_function_words"
    return False, ft_lab, "fasttext_disagrees"


def run() -> dict:
    conf = C.load_config()
    cfg = conf["language"]
    if not C.stage_completed("clean"):
        raise RuntimeError("clean stage is not completed; run `corpus_manager.py clean` first.")
    fasttext_model()
    C.mark_stage("filter", "running")
    stats = {}
    try:
        for src, scfg in conf["sources"].items():
            s = {"input_docs": 0, "kept_docs": 0, "rejected_by_reason": Counter(),
                 "detected_language": Counter(), "accept_path": Counter(), "domain": Counter(),
                 "register": Counter(), "content_type": Counter()}
            lcfg = {**cfg, **scfg.get("language_overrides", {})}
            inp = C.CLEANED_DIR / f"{src}.jsonl.gz"
            out = C.FILTERED_DIR / f"{src}.jsonl.gz"
            rej = C.REJECTED_DIR / "language" / f"{src}.jsonl.gz"
            with C.JsonlWriter(out) as w, C.JsonlWriter(rej) as rw:
                for d in C.iter_jsonl(inp):
                    s["input_docs"] += 1
                    bad, _, _ = foreign_lines(d["text"])
                    if bad:
                        # Bilingual pages: drop only the foreign-language lines, keep the Mongolian.
                        kept_lines = [l for i, l in enumerate(d["text"].split("\n")) if i not in bad]
                        new_text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip()
                        min_chars = scfg.get("cleaning_overrides", {}).get("min_chars", conf["cleaning"]["min_chars"])
                        if len(new_text) >= min_chars:
                            d["foreign_lines_removed"] = len(bad)
                            d["text"] = new_text
                            d["character_count"] = len(new_text)
                            d["word_count"] = C.word_count(new_text)
                            d["content_hash"] = C.content_hash(new_text)
                            s["foreign_lines_removed_docs"] = s.get("foreign_lines_removed_docs", 0) + 1
                    sig = language_signals(d["text"])
                    ff, flangs = paragraph_foreign_fraction(d["text"])
                    sig["paragraph_foreign_fraction"] = round(ff, 4)
                    ok, lang, why = decide(sig, ff, lcfg)
                    s["detected_language"][lang] += 1
                    if not ok:
                        s["rejected_by_reason"][why] += 1
                        rw.write({"id": d["id"], "source": src, "source_url": d.get("source_url"),
                                  "stage": "language", "reason": why, "detected_language": lang,
                                  "signals": sig, "paragraph_langs": dict(flangs),
                                  "character_count": d["character_count"], "text_preview": d["text"][:400]})
                        continue
                    s["accept_path"][why] += 1
                    d["language"] = "mn"
                    d["language_signals"] = sig
                    d["lang_confidence"] = round(max(sig["fasttext_mn_prob"],
                                                     min(1.0, sig["mn_function_word_ratio"] / 0.15)), 4)
                    d["source_priority"] = scfg["source_priority"]
                    annotate(d, sig["mn_function_word_ratio"])
                    for k in ("domain", "register", "content_type"):
                        s[k][d[k]] += 1
                    w.write(d)
                    s["kept_docs"] += 1
            if C.count_jsonl(out) != s["kept_docs"]:
                raise RuntimeError(f"{out}: count mismatch after write")
            for k in ("rejected_by_reason", "detected_language", "accept_path", "domain", "register",
                      "content_type"):
                s[k] = dict(s[k].most_common())
            stats[src] = s
            print(f"[filter] {src}: kept {s['kept_docs']}/{s['input_docs']}; languages {s['detected_language']}",
                  flush=True)
    except BaseException as e:
        C.mark_stage("filter", "failed", error=f"{type(e).__name__}: {e}")
        raise
    C.atomic_write_json(C.REPORTS_DIR / "language_stats.json", stats)
    C.mark_stage("filter", "completed", stats_file="data/pretraining/reports/language_stats.json",
                 outputs=[C.file_fingerprint(C.FILTERED_DIR / f"{s}.jsonl.gz") for s in conf["sources"]])
    C.invalidate_after("filter")
    return stats


if __name__ == "__main__":
    run()
