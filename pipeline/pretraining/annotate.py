"""Deterministic document annotation: domain, register, content type, quality.

Everything here is a transparent heuristic over word statistics. The labels
are *measurements produced by rules*, not human judgements, and reports
always describe them as heuristic labels.

Domain
    Mongolian is agglutinative ("програм", "програмчлал", "програмын"), so
    lexicon entries are *stems* matched as word prefixes. Stems shorter than
    4 letters only match whole words, because short prefixes over-match
    ("эм" medicine would match "эмэгтэй" woman). A document gets the domain
    with the highest keyword density if it has >= 3 hits and >= 2.5 hits per
    1000 words; otherwise ``general``.

Register (formal vs. conversational)
    Rate of conversational markers: 1st/2nd person pronouns, sentence-final
    particles (шүү, дээ, юм аа), question particles (уу/үү/вэ/бэ), laughter,
    exclamations. Measured per word.

Quality score (0..1)
    Combination of Mongolian function-word density, lexical diversity,
    sentence-final punctuation, low digit share and length. Used only to
    choose which copy to keep among duplicates and for reporting.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from urllib.parse import urlparse

import common as C

DOMAIN_STEMS: dict[str, list[str]] = {
    "technology": ["технологи", "компьютер", "ухаалаг утас", "гар утас", "интернет", "апп", "аппликейшн",
                   "смартфон", "iphone", "samsung", "android", "гаджет", "хиймэл оюун", "робот", "цахим",
                   "дижитал", "техник", "процессор", "батарей", "дэлгэц", "wifi", "5g", "tesla", "google",
                   "microsoft", "apple", "chatgpt", "ai"],
    "programming": ["програмчлал", "программчлал", "программист", "програмист", "python", "javascript",
                    "java", "алгоритм", "өгөгдлийн сан", "database", "frontend", "backend", "github",
                    "хөгжүүлэгч", "developer", "програм хангамж", "software", "код бич", "кодлол", "linux",
                    "html", "css", "api", "sql", "debug", "bug"],
    "education": ["сургууль", "сурагч", "багш", "их сургууль", "оюутан", "боловсрол", "хичээл", "шалгалт",
                  "элсэлт", "сургалт", "цэцэрлэг", "ЭЕШ", "диплом", "магистр", "доктор", "тэтгэлэг"],
    "science": ["шинжлэх ухаан", "судалгаа", "эрдэмтэн", "физик", "хими", "биологи", "сансар",
                "молекул", "генетик", "лаборатори", "туршилт", "одон орон", "нано", "эволюц", "квант", "гариг",
                "математик", "геологи", "уур амьсгал"],
    "history": ["түүх", "хаан", "эзэнт гүрэн", "чингис", "нууц товчоо", "археологи", "хүннү", "манж",
                "богд", "хувьсгал", "дэлхийн дайн", "эрин үе", "дурсгал", "хаант улс", "ван", "ноён"],
    "culture": ["соёл", "уламжлал", "ёс заншил", "цагаан сар", "наадам", "урлаг", "театр", "музей",
                "хөөмий", "морин хуур", "дээл", "бүжиг", "зан үйл", "шашин", "бурхан", "лам"],
    "literature": ["шүлэг", "роман", "зохиол", "зохиолч", "яруу найраг", "өгүүллэг", "уран зохиол",
                   "найрагч", "үлгэр", "тууж", "номын", "ном "],
    "entertainment": ["кино", "жүжигчин", "дуучин", "шоу", "хамтлаг", "клип", "цуврал", "нэвтрүүлэг",
                      "телевиз", "k-pop", "kpop", "netflix", "дуу ", "дуугаа", "концерт", "продюсер",
                      "алдартан", "загвар өмсөгч", "оскар", "холливуд", "hollywood"],
    "gaming": ["тоглоом", "playstation", "xbox", "nintendo", "esports", "киберспорт", "гэймэр", "gamer",
               "dota", "pubg", "minecraft", "fortnite", "steam", "mobile legends", "league of legends",
               "counter-strike", "valorant"],
    "relationships": ["хайр", "хайрт", "найз залуу", "найз охин", "гэрлэлт", "хурим", "салалт", "хосууд",
                      "болзоо", "эхнэр", "нөхөр", "хадам", "сэтгэл хөдл", "үерхэ", "атаархал", "гэрлэ"],
    "workplace": ["ажилтан", "ажил олгогч", "цалин", "менежер", "оффис", "ажлын байр", "карьер",
                  "ажилчин", "ажилгүй", "ажилд ор", "ажлаас", "ажил хий", "хамт олон", "резюме", "cv",
                  "ярилцлага", "дарга"],
    "finance": ["банк", "зээл", "төгрөг", "ам.доллар", "хөрөнгө", "хувьцаа", "санхүү", "эдийн засаг",
                "инфляц", "татвар", "төсөв", "валют", "хөрөнгө оруулалт", "бирж", "үнэт цаас", "ипотек",
                "орлого", "зарлага", "хадгаламж", "крипто", "биткойн", "bitcoin"],
    "sports": ["спорт", "хөлбөмбөг", "сагсан бөмбөг", "бөхийн", "барилдаан", "тамирчин", "аварга",
               "медаль", "олимп", "тэмцээн", "шигшээ баг", "бокс", "жүдо", "волейбол", "теннис", "уралдаан",
               "дасгалжуулагч", "nba", "fifa", "ufc", "хурдан морь"],
    "politics": ["ерөнхийлөгч", "ерөнхий сайд", "их хурал", "засгийн газар", "улс төр", "сонгууль",
                 "парламент", "яамны", "сайд ", "тогтоол", "хууль тогтоо", "намын", "ардчилсан нам",
                 "ардын нам", "дипломат", "элчин сайд"],
    "health": ["эрүүл мэнд", "эмнэлэг", "эмч", "өвчин", "вирус", "ковид", "covid", "хоол тэжээл",
               "витамин", "даралт", "хорт хавдар", "дархлаа", "вакцин", "эмчилгээ", "жирэмсэн", "шүд"],
    "humor": ["инээд", "хошин", "онигоо", "хошигнол", "хөгийн", "мем", "meme", "шог зураг", "наргиа",
              "тоглоом шоглоом", "хаха", "хахаха", "lol"],
    "nature_travel": ["аялал", "жуулчин", "байгаль", "нуур", "уул ", "гол мөрөн", "амьтан", "ан амьтан",
                      "цөл", "ой мод", "агаар", "цаг агаар", "хүрээлэн буй орчин", "бохирдол"],
}

CONVERSATIONAL_WORDS = {
    "би", "чи", "та", "бид", "миний", "чиний", "таны", "надад", "чамд", "танд", "намайг", "чамайг",
    "таныг", "бидний", "шүү", "дээ", "юмаа", "байнаа", "шд", "хаха", "хахаха", "lol", "за",
    "тэгээд", "тэгэхээр", "яах", "яагаад", "үнэхээр", "ёстой", "ер", "нээрээ", "аан", "өө", "ээ",
    "уу", "үү", "вэ", "бэ", "юу", "яасан", "болохоо", "мэдэхгүй", "ок", "ok", "okay", "бро", "найзаа",
}

MN_FUNCTION_WORDS = {
    "нь", "бол", "энэ", "тэр", "юм", "байна", "байгаа", "байсан", "байдаг", "болон", "ба", "бөгөөд",
    "гэж", "гэсэн", "гэдэг", "дээр", "доор", "хүртэл", "тул", "учир", "мөн", "ч", "л", "бас", "их",
    "маш", "хамгийн", "бүх", "одоо", "өөр", "өөрийн", "би", "чи", "та", "бид", "тэд", "миний", "чиний",
    "таны", "түүний", "манай", "бидний", "үү", "уу", "вэ", "бэ", "юу", "хэн", "яаж", "яагаад", "хаана",
    "хэзээ", "гээд", "гэв", "гэх", "бий", "биш", "болно", "болсон", "байх", "байж", "байв", "нэг",
    "хоёр", "жил", "оны", "онд", "сар", "хүн", "хүмүүс", "үед", "тухай", "шиг", "адил", "гэхдээ",
    "харин", "эсвэл", "эсхүл", "ямар", "ийм", "тийм", "тэгээд", "хэрэв", "зөвхөн", "бүр", "ялангуяа",
    "энэхүү", "уг", "тус", "дахь", "дахин", "болох", "байлаа", "гэнэ", "дээ", "шүү", "юмаа", "байжээ",
    "болжээ", "гэжээ", "мэт", "байгаагаа", "түүнчлэн", "хэд", "хэдэн", "зэрэг", "бүхий", "үүнд", "буюу",
    "тэгвэл", "надад", "чамд", "танд", "энд", "тэнд", "одоогоор", "аль", "хоорондоо", "хамт",
}

RU_FUNCTION_WORDS = {
    # Single letters (и, в, с, к, о, а, у) are excluded: in Mongolian text they are name
    # initials ("Б.Бат") and wrestling ranks ("а.а", "с.з"). "он" (= year) and
    # "за" (= well/OK) are common Mongolian words, so they are excluded too.
    "не", "на", "что", "по", "это", "как", "для", "от", "из", "но", "то", "все", "она", "они", "мы", "вы", "был", "была", "были", "так", "же", "уже",
    "или", "бы", "до", "при", "его", "её", "ее", "только", "если", "когда", "также", "можно",
    "нет", "да", "есть", "этого", "этот", "эта", "который", "которые", "чтобы", "после", "более",
    "очень", "где", "без", "под", "над", "вот", "ещё", "еще",
}

NEWS_HOST_HINTS = ("news", "medee", "sonin", "montsame", "ikon", "gogo", "zindaa", "unuudur", "shuud",
                   "baabar", "eagle", "olloo", "isee", "polit", "time.mn", "dnn", "itoim", "mminfo",
                   "niitlelch", "ugluu", "undesten", "eguur", "zarig", "today", "mongolnews", "breakingnews",
                   "news.xopom", "livetv", "peak.mn", "dorgio", "vip76", "shudarga", "mass.mn")
FORUM_HINTS = ("forum", "asuult", "board", "/thread", "/topic", "showthread", "viewtopic", "reddit",
               "qa.", "question", "zovlogoo")
BLOG_HINTS = ("blog", "wordpress", "blogspot", "medium.com", "tumblr", "niitlel")
GOV_HINTS = (".gov.mn", "legalinfo", "parliament.mn", "president.mn")
EDU_HINTS = (".edu.mn", "num.edu", "must.edu", "msue.edu")
SHOP_HINTS = ("shop", "zarnaa", "unegui", "market", "store", "deal")


def _build_stem_index():
    single, multi = {}, []
    for dom, stems in DOMAIN_STEMS.items():
        for s in stems:
            s2 = s.casefold().strip()
            if " " in s2 or "." in s2 or "-" in s2:
                multi.append((s2, dom, s.endswith(" ")))
            else:
                single.setdefault(s2, []).append(dom)
    return single, multi


_SINGLE, _MULTI = _build_stem_index()

# Common words that start with a domain stem but mean something else.
PREFIX_EXCLUDE = {
    "хаана", "хаанаас", "хаанаа", "хайрцаг", "хайрцгийг", "хайрцагт", "хайрга", "хайрган", "түүхий",
    "банкет", "ноёрхол", "соёолж", "шоул", "хими", "эмээ", "сайдаа",
}
_MAX_STEM = max(len(s) for s in _SINGLE)


def domain_scores(lw: list[str], low_text: str) -> Counter:
    hits: Counter = Counter()
    for w in lw:
        if w in _SINGLE:
            for d in _SINGLE[w]:
                hits[d] += 1
            continue
        if w in PREFIX_EXCLUDE or w.startswith("түүхий") or w.startswith("хайрц"):
            continue
        for L in range(min(len(w) - 1, _MAX_STEM), 3, -1):  # prefix match, stems >= 4 chars
            doms = _SINGLE.get(w[:L])
            if doms:
                for d in doms:
                    hits[d] += 1
                break
    for phrase, dom, _ in _MULTI:
        c = low_text.count(phrase)
        if c:
            hits[dom] += c
    return hits


def classify_domain(lw: list[str], low_text: str) -> tuple[str, list[str], dict]:
    hits = domain_scores(lw, low_text)
    n = max(len(lw), 1)
    ranked = [(d, c) for d, c in hits.most_common() if c >= 3 and 1000 * c / n >= 2.5]
    if not ranked:
        return "general", [], dict(hits)
    return ranked[0][0], [d for d, _ in ranked[1:3]], dict(hits)


def content_type_for(doc: dict) -> str:
    if doc["source"] == "wikipedia_mn":
        return "encyclopedia_article"
    url = (doc.get("source_url") or "").lower()
    host = (urlparse(url).hostname or "").removeprefix("www.") if url else ""
    if any(h in url for h in FORUM_HINTS):
        return "forum"
    if any(h in host for h in GOV_HINTS):
        return "government"
    if any(h in host for h in EDU_HINTS):
        return "education_site"
    if "wikipedia.org" in host:
        return "encyclopedia_article"
    if any(h in url for h in BLOG_HINTS):
        return "blog"
    if any(h in host for h in NEWS_HOST_HINTS) or re.search(r"/(?:news|medee|post|article)s?/", url):
        return "news"
    if any(h in host for h in SHOP_HINTS):
        return "commercial"
    return "web_page"


def conversational_rate(lw: list[str], text: str) -> float:
    if not lw:
        return 0.0
    markers = sum(1 for w in lw if w in CONVERSATIONAL_WORDS)
    markers += text.count("?") + text.count("!") * 0.5
    return markers / len(lw)


def register_for(rate: float) -> str:
    if rate >= 0.06:
        return "conversational"
    if rate >= 0.03:
        return "mixed"
    return "formal"


def quality_score(text: str, lw: list[str], mn_fw_ratio: float) -> float:
    n = len(lw)
    if n == 0:
        return 0.0
    uniq = len(set(lw)) / n
    lines = [l for l in text.split("\n") if l.strip()]
    end_punct = sum(1 for l in lines if l.rstrip()[-1:] in ".!?…»\"”:;)") / max(len(lines), 1)
    digits = sum(ch.isdigit() for ch in text) / max(len(text), 1)
    s_fw = min(1.0, mn_fw_ratio / 0.15)
    s_uniq = min(1.0, uniq / 0.5) if n > 50 else 0.7
    s_len = min(1.0, math.log10(max(n, 1)) / 3.0)          # 1000 words -> 1.0
    s_digit = max(0.0, 1.0 - digits / 0.15)
    score = 0.35 * s_fw + 0.2 * s_uniq + 0.2 * end_punct + 0.15 * s_len + 0.1 * s_digit
    return round(score, 4)


def annotate(doc: dict, mn_fw_ratio: float) -> dict:
    text = doc["text"]
    lw = [w.casefold() for w in C.words(text)]
    low = text.casefold()
    dom, secondary, _ = classify_domain(lw, low)
    rate = conversational_rate(lw, text)
    doc["domain"] = dom
    doc["secondary_domains"] = secondary
    doc["content_type"] = content_type_for(doc)
    doc["register"] = register_for(rate)
    doc["conversational_rate"] = round(rate, 4)
    doc["quality_score"] = quality_score(text, lw, mn_fw_ratio)
    return doc
