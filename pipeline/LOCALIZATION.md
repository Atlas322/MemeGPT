# MemeGPT — Mongolian localization pipeline

The 10,000 English imgflip memes in `data/processed/memes_en_10k.json` were localized into
Mongolian by Claude Code worker subagents (one 100-record batch per worker, 8 in parallel).
No external translation API was used. The Python scripts here only orchestrate, validate,
deduplicate, merge, split and report. They never generate translations.

## Commands (run from the repo root)

```bash
.venv/bin/python pipeline/loc_manager.py status        # progress summary
.venv/bin/python pipeline/loc_manager.py recover       # re-validate everything after an interruption
.venv/bin/python pipeline/loc_manager.py pending       # batch numbers still to localize
.venv/bin/python pipeline/loc_manager.py check N       # validate a worker's raw output
.venv/bin/python pipeline/loc_manager.py finalize N    # validate + merge + mark batch N completed
.venv/bin/python pipeline/validate_localization.py --strict   # full localization QA -> localization/quality_report.json
.venv/bin/python pipeline/review_tools.py apply        # re-apply reviewer fixes / instruction-audit patches
.venv/bin/python pipeline/build_mn_dataset.py          # final datasets + 80/10/10 split
.venv/bin/python pipeline/validate_dataset.py          # checks the built files
.venv/bin/python pipeline/train_tokenizer_mn.py        # new tokenizer + report
```

**Resuming after an interruption:** run `recover`, then `pending`. Then hand the pending
batch numbers to localization workers, which follow the claim, write raw, check, finalize
steps (see "Worker protocol"). Completed batches are never translated again.

## Layout

```
data/processed/localization/
  inputs/batch_NNNN.json        compact worker input (id, template, captions)
  raw/batch_NNNN/part_*.jsonl   worker output: localization fields only
  batches/batch_NNNN.jsonl      merged = untouched source fields + localization fields
  manifest.json                 per batch: ids, status, accepted/rejected, errors, retry_count
  progress.json  errors.jsonl  quality_report.json
  precheck_rejections.json      deterministic duplicate/near-duplicate rejections
  validation_exceptions.json    2 manually reviewed exceptions (Latin-only captions on purpose)
  review/                       review samples, reviewer fixes, instruction-audit patches, results
```

**Worker protocol:** a worker runs `claim N`, writes the raw part files, and runs `check N` until
it reports 0 errors. Then it runs `finalize N`. Finalize validates again, merges the record with
its source metadata, and writes the batch file atomically. It updates the manifest under a file
lock. A batch is only marked `completed` after it passes validation. `recover` re-finalizes any
batch whose raw files are newer than its output.

## Process and decisions

1. **Pre-checks (script):** 23 records were rejected as `near_duplicate`, meaning ≥90% word
   overlap with a more popular meme on the same template. Exact duplicates on the same template:
   0. Caption-count mismatches: 0.
2. **Localization:** 100 worker agents. A 2-batch pilot was reviewed first, then the prompt was
   tuned to try harder at adapting puns before rejecting them.
3. **Independent review:** 4 reviewer agents checked a stratified sample of 384 records. That's
   up to 6 accepted per template across all 44 templates, preferring distinct topics, plus 120
   random rejections. Scores (1–5): naturalness 3.93, humor 3.93, instruction 3.44, caption
   length OK 97.7%. They found 0 wrong rejections and 4 wrong acceptances; 51 records were fixed.
4. **Dataset-wide instruction audit:** the review showed instructions often gave away the
   punchline or named the template. All 8,354 accepted instructions were audited by 25 agents.
   937 records were patched: 413 revealed the punchline, 391 named or described the template,
   64 copied a caption, 39 were unnatural, 16 misread the joke, and 14 had caption fixes.
5. **Post-localization dedup (build step):** 15 accepted records had Mongolian captions identical
   to another record on the same template. They were moved to `rejected.json` as `duplicate`
   with `dedup_stage: post_localization`. The batch files keep the original history.
6. **Leakage-safe split:** records are grouped (union-find) when they have identical English
   captions, the same long content caption, or ≥60% content-word overlap (EN or MN) on the same
   template. Template formula words (in ≥25% of a template's records) are ignored. That gives
   8,149 groups, the largest with 7 records. Whole groups are assigned greedily (seed 42) to
   keep each template close to 80/10/10.

`renderer_ready` is true only when the template image exists, the template is `annotated`, and
its `text_regions` count equals the caption count. Only Drake Hotline Bling (181913649) meets
this today, so the renderer-ready subset has 216 records. No text regions were fabricated.
Annotating more templates in `templates/registry.json` and re-running `build_mn_dataset.py`
(after `recover`, which recomputes the flag) will grow the subset.

## Results (measured)

| | |
|---|---|
| Source records | 10,000 |
| Processed / pending / failed | 10,000 / 0 / 0 |
| Accepted (final, after post-dedup) | **8,339** |
| Rejected (final) | 1,661 |
| Train / val / test | 6,674 / 833 / 832 (all 44 templates in each split) |
| Renderer-ready | 216 (Drake only) |

Final rejection reasons: untranslatable_wordplay 424, low_quality 385, invalid_caption 317,
hateful_content 303, engagement_bait 155, other 27, near_duplicate 23, duplicate 15, spam 9,
private_information 3.

Full distributions (topic, style, template, caption lengths, warnings) are in
`data/processed/quality_report.json`.

Known limitations:
- The topics `programming` (9) and `salary` (6) are almost absent from this source data.
- `other` is large (1,162) because many memes are general absurd humor.
- 519 validation warnings remain. Almost all are captions without Cyrillic that are brand or
  game names, such as Fortnite, Minecraft and YouTube.
- Translations were spot-reviewed, not exhaustively. The sample averaged about 3.9/5 for
  naturalness and humor.

## Text format and tokenizer changes

```
<BOS>
<INSTRUCTION> Аймшгийн киноны дүрүүд дандаа буруу шийдвэр гаргадаг тухай meme хий.
<TOPIC> movies
<STYLE> irony
<TEMPLATE> 124822590
<CAPTION_1> Гарцаагүй үхэл
<CAPTION_2> Аюулгүй зам
<CAPTION_3> Аймшгийн киноны өсвөр насныхан
<EOS>
```

`train/val/test.jsonl` also carry `prompt` (`<BOS>` and the `<INSTRUCTION>` line) and
`completion` (topic, style, template, captions, `<EOS>`), plus `text = prompt + completion`.
Topic and style are part of the completion, so the model also learns to plan them. Leave them
out of the loss mask if you want to supply them at inference instead.

**Required tokenizer change:** the existing `tokenizers/meme_bpe.model` (1,024 pieces, trained
on the old synthetic data) only defines `<BOS>`/`<EOS>`. It splits `<INSTRUCTION>` into 12
pieces and has no byte fallback. `pipeline/train_tokenizer_mn.py` trains
`tokenizers/memegpt_mn_bpe.model` instead and leaves the old one untouched:
- vocab 4,000 and byte fallback.
- identity normalization, so characters like ², ™ and newlines are kept exactly.
- user-defined symbols for the 11 structural markers, the 44 template ids and `\n`. Each one
  is a single token.
- Measured: 0 unknown tokens and 0 round-trip mismatches on all splits. Mean 58.8 tokens per
  example, p95 80. Only 5 of 8,339 examples exceed 128 tokens.

To use it, point `BPETokenizer(model_path="tokenizers/memegpt_mn_bpe.model")` at the new model
in `src/train_bpe.py`. Note that `pad_id` is 1 and there are no built-in BOS/EOS ids, because
the markers are text symbols.

## Training recommendation: prompt-loss masking

`src/train_bpe.py` currently samples random 128-token windows from the concatenated text and
computes loss on every token. For instruction-conditioned generation:
1. Train per example: encode `prompt` and `completion` separately and pad to `block_size`.
   Pack whole examples only, never cut mid-example.
2. Set the labels for prompt tokens and padding to `-100` (ignored by `F.cross_entropy`), so the
   loss covers only topic, style, template and captions.
3. `block_size` 128 covers 99.9% of examples. Drop or raise it for the 5 longer ones.
4. At inference, feed `<BOS>\n<INSTRUCTION> ...\n` and stop at `<EOS>`. Parse `<TEMPLATE>` and
   `<CAPTION_i>`, and check the caption count against the registry before rendering.

Model training has not been started.

## License

Every source record has `license: null`, meaning unknown. Source URLs are preserved. This dataset
is **not** cleared for redistribution.
