# MemeGPT v3 — Mongolian pretraining corpus pipeline

MemeGPT-ийн meme SFT-ээс өмнө хийх **general Mongolian pretraining**-д зориулсан, бодитоор цуглуулсан,
цэвэрлэсэн, deduplicate хийсэн, reproducible Mongolian Cyrillic корпус бүтээх pipeline.
Ямар ч LLM API, synthetic text, орчуулга ашиглахгүй. Бүх боловсруулалт deterministic Python.

## Stage-ууд

```
research ──► collect ──► clean ──► filter ──► deduplicate ──► split ──► validate ──► report
 catalog     raw/         cleaned/  filtered/   deduplicated/    splits/    exit≠0 on    quality_report
 (approved   (jsonl.gz)   rejected/ rejected/   rejected/dedup   *.jsonl    critical     samples/
  only)                   clean,    language                     *.txt      errors
                          quarantine
```

| Stage | Файл | Юу хийдэг |
|---|---|---|
| research | `research_sources.py` (+ `source_catalog_extra.json`) | Source catalog; `--verify` нь HF API-аар live дахин шалгана. Зөвхөн `approved` source татагдана. |
| collect | `collect_sources.py`, `collect_huggingface.py`, `collect_text.py`, `collect_wikipedia.py` | Wikipedia parquet-ийг бүтнээр (SHA-256 шалгаж), FineWeb-2-г **parquet row group**-оор HTTP Range request ашиглан хэсэгчлэн, Common Voice-г pinned commit-оор татна. |
| clean | `clean_corpus.py` | NFC, HTML/entity, zero-width, tracking URL, boilerplate (2-pass line census), PII mask, document-level quality rules. |
| filter | `filter_language.py`, `annotate.py` | Mongolian language ID (script + foreign letters + function words + fastText lid.176 + paragraph check), domain/register/quality annotation. |
| deduplicate | `deduplicate.py` | Exact (content hash) + MinHash/LSH near-dup, cross-source, cluster/group, meme val/test leakage. |
| split | `split_corpus.py` | Group-aware, source-stratified, seed=42 deterministic split; JSONL + TXT. |
| validate | `validate_corpus.py` | 13 шалгалт; critical алдаа бол exit code 1. |
| report | `inspect_corpus.py` | Distribution, rejection reason, review sample, `quality_report.{json,md}`. |

## Commands

```bash
cd MemeGPT
.venv/bin/python pipeline/pretraining/corpus_manager.py research --verify
.venv/bin/python pipeline/pretraining/corpus_manager.py run-all --profile pilot        # ~1.4M ref tokens
.venv/bin/python pipeline/pretraining/corpus_manager.py run-all --profile production   # ~10M ref tokens
.venv/bin/python pipeline/pretraining/corpus_manager.py status
.venv/bin/python pipeline/pretraining/corpus_manager.py resume                         # тасарсан газраас
.venv/bin/python pipeline/pretraining/corpus_manager.py validate                       # exit 0 = OK
.venv/bin/python -m unittest tests/test_pretraining_pipeline.py -v
```

Нэг stage тусад нь: `collect | clean | filter | deduplicate | split | validate | report`.

### Resume ба idempotency

* Stage-ийн төлөв `data/pretraining/manifests/pipeline_manifest.json`-д. Stage нь output-оо дахин уншиж
  тоолж шалгасны дараа л `completed` болно. Stage дахин ажиллавал дараагийн бүх stage `stale` болно.
* Collection нь row group бүрийг тусдаа atomic файл (`raw/<source>/part-*.jsonl.gz`) болгодог тул
  тасарвал дууссан row group-уудыг дахин татахгүй.
* Row group-уудыг `sha256(seed|source|file|rg)`-ээр эрэмбэлдэг → production profile нь pilot-ийн **superset**.
* Dataset revision (git commit SHA) анх resolve хийгдээд manifest-д pin хийгдэнэ.
* Бүх бичилт `tmp → os.replace` (atomic). gzip `mtime=0` → byte-identical output.

## Document schema (`splits/*.jsonl`)

| Field | Тайлбар |
|---|---|
| `id` | `<source>-<sha1(source|source_document_id)[:16]>`, deterministic |
| `text` | Цэвэрлэсэн текст; paragraph-ууд `\n`/`\n\n`-ээр хадгалагдсан |
| `language` | Үргэлж `"mn"` (filter-ийг давсан) |
| `source`, `source_url`, `source_document_id`, `source_meta` | Provenance (FineWeb dump, date, language_score, ...) |
| `license`, `license_scope` | Source-level лиценз ба хамрах хүрээ (web: dataset-level ODC-By; хуудас тус бүрийн copyright тодорхойгүй) |
| `domain`, `secondary_domains`, `content_type`, `register` | **Heuristic** label (keyword stem / URL), хүний label биш |
| `character_count`, `word_count`, `ref_tokens` | `ref_tokens` = MemeGPT v2 tokenizer-ээр (түр reference) |
| `content_hash` | Normalized SHA-256 (exact dedup) |
| `quality_score`, `lang_confidence`, `conversational_rate` | Deterministic heuristic оноо |
| `cluster_id`, `group_id`, `split` | Dedup cluster, related group (split-ийн нэгж), split |

## Document boundary → special token

`splits/*.txt` нь document бүрийн араас **зөвхөн `<|endoftext|>` агуулсан мөр** тавьдаг
(validator нь ямар ч document энэ string-ийг агуулахгүйг шалгадаг). Tokenizer v3 ба pretraining
dataset бэлтгэхэд:

1. Tokenizer v3-ийг `splits/train.jsonl`-ийн `text`-ээр л train хийнэ (val/test-ийг ашиглахгүй → leakage-гүй).
2. `<|endoftext|>` (эсвэл `<EOS>`)-г SentencePiece `user_defined_symbols`-д нэмж **ганц token** болгоно.
   Мөн `[PHONE]`, `[ID_NUMBER]` placeholder-уудыг ганц token болгох нь зүйтэй.
3. Pretraining dataset: document бүрийг `ids(text) + [EOS]` болгоод залгаж, context window (жишээ нь 256)
   -аар хуваана. Attention нь document хооронд "харж" болох ч EOS нь model-д хил заана; илүү цэвэр
   хувилбар бол document-masked attention (block-diagonal mask) юм.
4. Canonical нь JSONL; TXT бол зөвхөн тав тухтай derived export.

## Architecture-ийн өөрчлөлт (санал болгосон бүтцээс)

* `data/pretraining/filtered/` нэмсэн — clean (text засвар) ба language filter (шийдвэр) хоёрыг
  тусад нь шалгаж, дахин ажиллуулах боломжтой болгосон.
* `data/pretraining/downloads/` — бүтнээр татсан жижиг файлууд (Wikipedia parquet, Common Voice);
  `tools/lid.176.ftz` — language-ID classifier.
* `annotate.py` — domain/register/quality heuristics-ийг language filter-ээс тусгаарласан.
* `collect_text.py` — GitHub pinned-commit text adapter (Common Voice).
* `config.json` — бүх threshold, profile, source config нэг газар.
* `checkpoints/` ашиглагдаагүй: resume-ийг manifest + atomic part файлууд хангадаг.

## Гол шийдвэрүүд (яагаад)

* **HPLT 2.0 khk_Cyrl rejected**: 5 shard-аас 5000/5000 doc-д Latin homoglyph substitution (`MoHroл yлcыH`).
  Lowercase `н` хүртэл Latin `H` болсон тул case алдагдсан; сэргээх нь текстийг дахин бичих болно.
* **Wikipedia ~30%-иар хязгаарласан** (4800 sample) — бүтэн Wikipedia (~18M ref token) корпусыг давамгайлна.
* **fastText-ийг ганцаар нь ашиглахгүй**: богино code-switched болон нэр ихтэй Mongolian-ийг `sah`/`ru` гэж
  буруу таньдаг нь энэ project-д баталгаажсан. Ө/Ү (Russian-д байхгүй) + Kazakh/Kyrgyz/Buryat-ийн
  онцгой үсэг (ң, һ, қ...) байхгүй + function word нягтрал нь нэмэлт нотолгоо болно.
* **Машин орчуулгын сэжигтэй хуудас quarantine**: гадаад host дээрх `/mn/`, `mn.*` хуудас (Хятадын
  үйлдвэрийн catalogue, content farm). Устгаагүй, `rejected/quarantine/`-д хадгалсан.
* **Leakage threshold**: ≥6 үг, ≥30 тэмдэгт. 4–5 үгтэй таарц (`юу хийгээд байгаа юм бэ`) нь түгээмэл
  хэллэг тул зөвхөн тайлагнана.
* **Богино document (<30 үг) MinHash-д оролцохгүй**: 5-gram Jaccard нь нэг өгүүлбэрт утгагүй.
