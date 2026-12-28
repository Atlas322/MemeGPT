"""Unit tests for the MemeGPT v3 pretraining corpus pipeline.

Run (no pytest needed):
    .venv/bin/python -m unittest tests/test_pretraining_pipeline.py -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline/pretraining"))

import numpy as np  # noqa: E402

import clean_corpus as CC  # noqa: E402
import common as C  # noqa: E402
import deduplicate as D  # noqa: E402
import filter_language as FL  # noqa: E402
import split_corpus as SP  # noqa: E402

CONF = C.load_config()
CLEAN_CFG = CONF["cleaning"]
LANG_CFG = CONF["language"]

MN_PARA = ("Монгол Улс нь Зүүн Хойд Азид оршдог, далайд гарцгүй улс юм. Нийслэл нь Улаанбаатар хот бөгөөд "
           "хүн амын тал орчим нь тэнд амьдардаг. Тус улсын нутаг дэвсгэр нь өргөн уудам тал хээр, "
           "өндөр уулс, говь цөлөөс бүрддэг. Монголчууд эрт дээр үеэс мал аж ахуй эрхэлж ирсэн бөгөөд "
           "энэ уламжлал одоо ч хадгалагдсаар байна. Сүүлийн жилүүдэд технологи, программ хангамжийн "
           "салбар хурдацтай хөгжиж, олон залуус developer болох сонирхолтой болжээ.")


class TestHashing(unittest.TestCase):
    def test_content_hash_ignores_case_space_punct(self):
        self.assertEqual(C.content_hash("Сайн байна уу?  Би сайн."), C.content_hash("сайн байна уу би сайн"))
        self.assertNotEqual(C.content_hash("Сайн байна уу"), C.content_hash("Сайн байна"))

    def test_stable_id_and_seeded_unit_deterministic(self):
        self.assertEqual(C.stable_doc_id("x", "1"), C.stable_doc_id("x", "1"))
        self.assertNotEqual(C.stable_doc_id("x", "1"), C.stable_doc_id("y", "1"))
        self.assertEqual(C.seeded_unit(42, "abc"), C.seeded_unit(42, "abc"))
        self.assertNotEqual(C.seeded_unit(42, "abc"), C.seeded_unit(43, "abc"))


class TestAtomicWriter(unittest.TestCase):
    def test_failed_write_leaves_no_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.jsonl.gz"
            with self.assertRaises(RuntimeError):
                with C.JsonlWriter(p) as w:
                    w.write({"a": 1})
                    raise RuntimeError("boom")
            self.assertFalse(p.exists())
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_roundtrip_gzip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.jsonl.gz"
            with C.JsonlWriter(p) as w:
                w.write({"text": "Өө, үнэн үү?"})
            self.assertEqual(list(C.iter_jsonl(p)), [{"text": "Өө, үнэн үү?"}])


class TestCleaning(unittest.TestCase):
    def test_code_switching_is_not_homoglyph(self):
        homo, legacy = CC.mixed_script_word_ratio(["SSD-ийн", "Bug-аа", "meme-ээ", "Facebook-ийн"])
        self.assertEqual((homo, legacy), (0.0, 0.0))

    def test_homoglyph_and_legacy_detected(self):
        homo, _ = CC.mixed_script_word_ratio(["MoHroл", "yлcыH"])
        self.assertEqual(homo, 1.0)
        _, legacy = CC.mixed_script_word_ratio(["хvvхэд", "ємнєх"])
        self.assertEqual(legacy, 1.0)

    def test_legacy_repair(self):
        t, n = CC.repair_legacy_v("хvvхдvvд ємнєх TV шоу")
        self.assertEqual(t, "хүүхдүүд өмнөх TV шоу")
        self.assertEqual(n, 2)

    def test_lowercase_homoglyph_repair_only(self):
        t, n = CC.repair_isolated_homoglyphs("автобус бa үйлчилгээ багасcан Oахака")
        self.assertEqual(t, "автобус ба үйлчилгээ багассан Oахака")  # uppercase O left alone
        self.assertEqual(n, 2)

    def test_suspected_mt_urls(self):
        self.assertTrue(CC.suspected_machine_translation("http://mn.jxkc.com/grinding-glass/"))
        self.assertTrue(CC.suspected_machine_translation("https://vicpd.ca/mn/2023/11/23/report/"))
        self.assertFalse(CC.suspected_machine_translation("https://mn.wikipedia.org/wiki/Монгол"))
        self.assertFalse(CC.suspected_machine_translation("https://legalinfo.mn/mn/detail/9491"))
        self.assertFalse(CC.suspected_machine_translation("https://ikon.mn/n/2abc"))

    def test_pii_masking(self):
        t, hits = CC.mask_pii("Утас: 9911-2233, имэйл bat@gmail.com, РД УБ99112233, email@example.com")
        self.assertIn("[PHONE]", t)
        self.assertIn("[ID_NUMBER]", t)
        self.assertNotIn("bat@gmail.com", t)
        self.assertEqual(hits, {"email": 1, "phone": 1, "regnum": 1})
        # Years and prices are not phone numbers
        t2, h2 = CC.mask_pii("2023 онд 1500 төгрөг")
        self.assertEqual(sum(h2.values()), 0)

    def test_clean_preserves_informal_and_english(self):
        text = MN_PARA + "\n\nХахаха, үнэхээр гоё шүү дээ! Bug-аа засах гэтэл шинэ гурван bug үүсгэчихлээ lol"
        doc = {"id": "t1", "source": "fineweb2_khk", "text": text, "source_url": "https://blog.example.mn/x",
               "content_type": "web_page"}
        out, reason, _ = CC.clean_document(doc, CLEAN_CFG, set())
        self.assertIsNone(reason)
        self.assertIn("Bug-аа засах гэтэл шинэ гурван bug үүсгэчихлээ lol", out["text"])
        self.assertIn("шүү дээ!", out["text"])
        self.assertIn("\n\n", out["text"])  # paragraph boundary kept

    def test_boilerplate_and_html_removed(self):
        text = MN_PARA + "\nСэтгэгдэл бичих\nХолбоотой мэдээ\n<div class=\"x\">цэвэр</div> &amp; дуусав."
        doc = {"id": "t2", "source": "fineweb2_khk", "text": text, "source_url": None, "content_type": "web_page"}
        out, reason, _ = CC.clean_document(doc, CLEAN_CFG, set())
        self.assertIsNone(reason)
        self.assertNotIn("Сэтгэгдэл бичих", out["text"])
        self.assertNotIn("<div", out["text"])
        self.assertIn("цэвэр & дуусав", out["text"])

    def test_spam_word_boundary(self):
        self.assertEqual(CC.SPAM_RE.findall("specialist мэргэжилтэн"), [])
        self.assertTrue(CC.SPAM_RE.findall("1xbet казино бооцоо"))


class TestLanguage(unittest.TestCase):
    def decide(self, text):
        sig = FL.language_signals(text)
        ff, _ = FL.paragraph_foreign_fraction(text)
        return FL.decide(sig, ff, LANG_CFG)

    def test_mongolian_accepted(self):
        self.assertTrue(self.decide(MN_PARA)[0])
        self.assertTrue(self.decide("Бидэнд тэр ямар хэрэгтэй юм бэ?")[0])  # short, fastText unsure

    def test_russian_rejected(self):
        ok, lang, _ = self.decide("Россия — государство в Восточной Европе и Северной Азии. Это самая большая "
                                  "страна в мире, и она имеет выход к трём океанам.")
        self.assertFalse(ok)

    def test_kazakh_rejected(self):
        ok, _, why = self.decide("Қазақстан Республикасы — Орталық Азияда орналасқан мемлекет. Елордасы — "
                                 "Астана қаласы. Халқының саны жиырма миллионнан асады және ол өсуде.")
        self.assertFalse(ok)
        self.assertEqual(why, "non_mongolian_cyrillic_letters")

    def test_mongolian_year_and_initials_not_russian(self):
        # "он" = year, "а.а"/"с.з" = wrestling ranks, "Б." = initial
        ok, _, why = self.decide("2015 он. а.а Н.Золбоо - с.з Б.Эрдэнэбуян. 2016 он. а.а Б.Бат - с.з Б.Болд. "
                                 "Үндэсний их баяр наадмын бөхийн барилдаан амжилттай өндөрлөв.")
        self.assertTrue(ok, why)

    def test_morphology_does_not_accept_russian(self):
        ok, _, _ = self.decide("В домах и на улицах было тихо, потому что все люди уже спали, а мы ещё "
                               "долго говорили о том, что будет завтра в городе.")
        self.assertFalse(ok)

    def test_english_rejected(self):
        self.assertFalse(self.decide("This is an English paragraph about software engineering and testing.")[0])


class TestMinHash(unittest.TestCase):
    def test_estimate_close_to_true_jaccard(self):
        h = D.MinHasher(256, 42)
        a = np.arange(0, 1000, dtype=np.uint64)
        b = np.arange(200, 1200, dtype=np.uint64)  # J = 800/1200
        est = float(np.mean(h.signature(a) == h.signature(b)))
        self.assertAlmostEqual(est, 800 / 1200, delta=0.08)

    def test_near_duplicate_text_similar_unrelated_not(self):
        h = D.MinHasher(128, 42)
        t1 = MN_PARA * 2
        t2 = MN_PARA * 2 + " Нэмэлт өгүүлбэр энд байна."
        t3 = ("Хөлбөмбөгийн шигшээ баг өчигдөр болсон тоглолтод гурав нэгийн харьцаатай хожлоо. Дасгалжуулагч "
              "тамирчдынхаа гаргасан амжилтад сэтгэл хангалуун байгаагаа хэвлэлийнхэнд мэдэгдэв.") * 2
        s1, s2, s3 = (h.signature(D.shingles(t, 5)) for t in (t1, t2, t3))
        self.assertGreater(float(np.mean(s1 == s2)), 0.8)
        self.assertLess(float(np.mean(s1 == s3)), 0.2)

    def test_union_find(self):
        uf = D.UnionFind()
        uf.union(1, 2)
        uf.union(3, 2)
        self.assertEqual(uf.find(3), uf.find(1))
        self.assertNotEqual(uf.find(4), uf.find(1))


class TestLeakage(unittest.TestCase):
    def test_long_caption_detected_short_phrase_not(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "val.jsonl"
            with C.JsonlWriter(p) as w:
                w.write({"id": "m1", "captions_mn": ["Bug-аа засах гэж оролдоод шинэ гурван bug үүсгэх",
                                                     "юу хийгээд байгаа юм бэ"], "instruction": None})
            idx = D.LeakageIndex([p], 30, 6)
            self.assertIsNotNone(idx.check("Өчигдөр би bug-аа засах гэж оролдоод шинэ гурван bug үүсгэх шиг болсон."))
            self.assertIsNone(idx.check("Чи юу хийгээд байгаа юм бэ гэж тэр асуув."))


class TestSplits(unittest.TestCase):
    def test_deterministic_group_preserving_and_stratified(self):
        groups = {f"g{i}": {"source": "a" if i % 2 else "b", "tokens": 100} for i in range(2000)}
        ratios = {"train": 0.9, "val": 0.05, "test": 0.05}
        a1 = SP.assign_splits(groups, ratios, 42)
        a2 = SP.assign_splits(dict(reversed(list(groups.items()))), ratios, 42)
        self.assertEqual(a1, a2)  # independent of input order
        for src in ("a", "b"):
            gs = [g for g in groups if groups[g]["source"] == src]
            val = sum(1 for g in gs if a1[g] == "val") / len(gs)
            self.assertAlmostEqual(val, 0.05, delta=0.01)
        self.assertNotEqual(a1, SP.assign_splits(groups, ratios, 7))


if __name__ == "__main__":
    unittest.main()
