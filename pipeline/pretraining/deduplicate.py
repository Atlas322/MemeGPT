"""Deduplicate stage: exact + near-duplicate removal across ALL sources,
plus leakage screening against held-out MemeGPT evaluation data.

1. Exact duplicates
   ``content_hash`` = SHA-256 of NFC+casefold text with punctuation/space
   differences removed. Same hash => same document.

2. Near duplicates: MinHash + LSH (no O(N^2) all-pairs comparison)
   * A document becomes a set S of word 5-grams ("shingles").
   * Jaccard(A, B) = |A ∩ B| / |A ∪ B|.
   * MinHash: for a random hash function h, P[min h(A) == min h(B)] =
     Jaccard(A, B). With k=128 independent hash functions
     h_i(x) = (a_i * x + b_i) mod p, the share of equal minima across the
     128-value "signature" is an unbiased Jaccard estimate.
   * LSH: split the signature into b=32 bands of r=4 rows. Two documents
     become *candidates* if any band is identical. P(candidate) =
     1 - (1 - J^r)^b, an S-curve with threshold ≈ (1/b)^(1/r) ≈ 0.42.
     Only candidates are compared, so cost is ~linear in N.
   * Candidates with estimated J >= 0.80 are duplicates (removed);
     J >= 0.50 are "related" and only grouped (kept, same split).

3. Selection. In every duplicate cluster we keep the copy with the best
   (source_priority, quality_score) — e.g. the Wikipedia original over a
   web mirror — and record the cluster.

4. Held-out leakage. Documents containing a full Mongolian caption or
   instruction from MemeGPT val/test (>= 4 words, >= 20 chars, normalized)
   or >= 50% of a held-out meme's word 8-grams are removed. Overlap with the
   meme *train* split is measured and reported only.

Short documents (< 30 words, e.g. single sentences) take part in exact
dedup only: word 5-gram Jaccard is meaningless for them and would merge
unrelated sentences sharing a common phrase.
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402

try:
    import xxhash

    def h32(s: str) -> int:
        return xxhash.xxh32_intdigest(s.encode("utf-8"))
except ImportError:  # pragma: no cover
    import zlib

    def h32(s: str) -> int:
        return zlib.crc32(s.encode("utf-8"))

MERSENNE_P = np.uint64((1 << 61) - 1)
MAX32 = np.uint64(0xFFFFFFFF)


class MinHasher:
    def __init__(self, num_perm: int, seed: int):
        rng = np.random.default_rng(seed)
        # a in [1, 2^32), b in [0, 2^32): a*x + b < 2^64 for 32-bit x, no overflow.
        self.a = rng.integers(1, 1 << 32, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, 1 << 32, size=num_perm, dtype=np.uint64)
        self.num_perm = num_perm

    def signature(self, shingle_hashes: np.ndarray) -> np.ndarray:
        sig = np.full(self.num_perm, MAX32, dtype=np.uint64)
        for start in range(0, len(shingle_hashes), 4096):  # bounded memory
            x = shingle_hashes[start:start + 4096].astype(np.uint64)[:, None]
            ph = ((x * self.a + self.b) % MERSENNE_P) & MAX32
            np.minimum(sig, ph.min(axis=0), out=sig)
        return sig.astype(np.uint32)


def shingles(text: str, n: int) -> np.ndarray:
    toks = C.normalize_for_hash(text).split()
    if len(toks) < n:
        return np.array([h32(" ".join(toks))], dtype=np.uint64)
    return np.unique(np.fromiter((h32(" ".join(toks[i:i + n])) for i in range(len(toks) - n + 1)),
                                 dtype=np.uint64))


class UnionFind:
    def __init__(self):
        self.p: dict[int, int] = {}

    def find(self, x: int) -> int:
        p = self.p
        p.setdefault(x, x)
        root = x
        while p[root] != root:
            root = p[root]
        while p[x] != root:
            p[x], x = root, p[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.p[rb] = ra
            else:
                self.p[ra] = rb


# --------------------------------------------------------------- leakage
class LeakageIndex:
    """Index of held-out meme captions/instructions for containment checks."""

    def __init__(self, paths: list[Path], min_chars: int, min_words: int, ngram: int = 8):
        self.first3: dict[tuple, list[tuple]] = defaultdict(list)
        self.ngram = ngram
        self.ngram_owner: dict[int, set] = defaultdict(set)
        self.meme_ngram_count: dict[str, int] = {}
        self.n_strings = 0
        self.n_memes = 0
        for p in paths:
            if not p.exists():
                continue
            for r in C.iter_jsonl(p):
                self.n_memes += 1
                strings = list(r.get("captions_mn") or [])
                if r.get("instruction"):
                    strings.append(r["instruction"])
                for s in strings:
                    norm = C.normalize_for_hash(s)
                    toks = tuple(norm.split())
                    if len(norm) >= min_chars and len(toks) >= min_words:
                        self.first3[toks[:3]].append(toks)
                        self.n_strings += 1
                toks = C.normalize_for_hash(" ".join(r.get("captions_mn") or [])).split()
                grams = {h32(" ".join(toks[i:i + ngram])) for i in range(len(toks) - ngram + 1)}
                if grams:
                    self.meme_ngram_count[r["id"]] = len(grams)
                    for g in grams:
                        self.ngram_owner[g].add(r["id"])

    def check(self, text: str) -> dict | None:
        toks = C.normalize_for_hash(text).split()
        for i in range(len(toks) - 2):
            cands = self.first3.get(tuple(toks[i:i + 3]))
            if cands:
                for c in cands:
                    if tuple(toks[i:i + len(c)]) == c:
                        return {"type": "full_string_containment", "match": " ".join(c)}
        hits: Counter = Counter()
        n = self.ngram
        for i in range(len(toks) - n + 1):
            owners = self.ngram_owner.get(h32(" ".join(toks[i:i + n])))
            if owners:
                hits.update(owners)
        for meme_id, c in hits.items():
            if c / self.meme_ngram_count[meme_id] >= 0.5:
                return {"type": "ngram_overlap", "meme_id": meme_id,
                        "overlap": round(c / self.meme_ngram_count[meme_id], 3)}
        return None


# --------------------------------------------------------------- main
def keep_key(meta: dict) -> tuple:
    return (-meta["source_priority"], -(meta["quality_score"] or 0.0), meta["id"])


def run() -> dict:
    conf = C.load_config()
    cfg = conf["dedup"]
    if not C.stage_completed("filter"):
        raise RuntimeError("filter stage is not completed; run `corpus_manager.py filter` first.")
    C.mark_stage("deduplicate", "running")
    try:
        inputs = [C.FILTERED_DIR / f"{s}.jsonl.gz" for s in conf["sources"]]
        hasher = MinHasher(cfg["num_perm"], conf["seed"])
        metas: list[dict] = []
        sigs: list[np.ndarray] = []
        sig_index: list[int] = []  # meta index for each signature row
        print("[dedup] pass 1: hashing + MinHash signatures", flush=True)
        for d in C.iter_many_jsonl(inputs):
            i = len(metas)
            metas.append({"id": d["id"], "source": d["source"], "content_hash": d["content_hash"],
                          "quality_score": d.get("quality_score"), "source_priority": d["source_priority"],
                          "chars": d["character_count"], "words": d["word_count"]})
            if d["word_count"] >= cfg["min_words_for_minhash"]:
                sigs.append(hasher.signature(shingles(d["text"], cfg["shingle_words"])))
                sig_index.append(i)
        n = len(metas)
        removed: dict[int, dict] = {}

        # ---- 1. exact duplicates
        by_hash: dict[str, list[int]] = defaultdict(list)
        for i, m in enumerate(metas):
            by_hash[m["content_hash"]].append(i)
        exact_clusters = 0
        for h, idxs in by_hash.items():
            if len(idxs) > 1:
                exact_clusters += 1
                idxs.sort(key=lambda j: keep_key(metas[j]))
                for j in idxs[1:]:
                    removed[j] = {"reason": "exact_duplicate", "kept": idxs[0], "similarity": 1.0}

        # ---- 2. near duplicates with LSH
        dup_uf, grp_uf = UnionFind(), UnionFind()
        sim_of: dict[tuple, float] = {}
        cand_pairs = 0
        if sigs:
            S = np.vstack(sigs)
            b, r = cfg["bands"], cfg["rows"]
            assert b * r == S.shape[1], "bands * rows must equal num_perm"
            for band in range(b):
                buckets: dict[bytes, list[int]] = defaultdict(list)
                block = np.ascontiguousarray(S[:, band * r:(band + 1) * r])
                for row in range(block.shape[0]):
                    buckets[block[row].tobytes()].append(row)
                for members in buckets.values():
                    if len(members) < 2:
                        continue
                    for k in range(1, len(members)):
                        x = members[k]
                        for y in members[max(0, k - cfg["max_bucket_compare"]):k]:
                            key = (y, x)
                            if key in sim_of:
                                continue
                            cand_pairs += 1
                            j = float(np.mean(S[x] == S[y]))
                            sim_of[key] = j
                            if j >= cfg["group_threshold"]:
                                grp_uf.union(sig_index[x], sig_index[y])
                            if j >= cfg["duplicate_threshold"]:
                                dup_uf.union(sig_index[x], sig_index[y])
        # clusters from duplicate edges
        comp: dict[int, list[int]] = defaultdict(list)
        for i in list(dup_uf.p):
            comp[dup_uf.find(i)].append(i)
        near_clusters = []
        for root, members in comp.items():
            alive = [m for m in members if m not in removed]
            if len(alive) < 2:
                continue
            alive.sort(key=lambda j: keep_key(metas[j]))
            keep = alive[0]
            near_clusters.append((keep, alive))
            for j in alive[1:]:
                removed[j] = {"reason": "near_duplicate", "kept": keep}
        # exact duplicates also join groups (so related copies never straddle splits)
        for j, info in removed.items():
            grp_uf.union(j, info["kept"])
            dup_uf.union(j, info["kept"])

        # ---- 3. held-out meme leakage
        lcfg = conf["leakage"]
        held = LeakageIndex(C.MEME_HELDOUT_PATHS, lcfg["min_caption_chars"], lcfg["min_caption_words"])
        train_idx = LeakageIndex([C.MEME_TRAIN_PATH], lcfg["min_caption_chars"], lcfg["min_caption_words"])
        short_idx = LeakageIndex(C.MEME_HELDOUT_PATHS, lcfg["report_min_caption_chars"],
                                 lcfg["report_min_caption_words"], ngram=10**6)
        short_matches = Counter()
        print(f"[dedup] leakage index: {held.n_memes} held-out memes, {held.n_strings} caption/instruction strings",
              flush=True)

        # ---- 4. pass 2: write outputs
        stats = Counter()
        cross_source = Counter()
        leak_records, train_overlap = [], 0
        per_source = defaultdict(lambda: Counter())
        out_path = C.DEDUP_DIR / "corpus.jsonl.gz"
        rem_path = C.REJECTED_DIR / "dedup" / "removed.jsonl.gz"
        with C.JsonlWriter(out_path) as w, C.JsonlWriter(rem_path) as rw:
            for i, d in enumerate(C.iter_many_jsonl(inputs)):
                assert d["id"] == metas[i]["id"], "input changed between passes"
                src = d["source"]
                per_source[src]["input_docs"] += 1
                cluster_id = metas[dup_uf.find(i)]["id"] if i in dup_uf.p else d["id"]
                group_id = metas[grp_uf.find(i)]["id"] if i in grp_uf.p else d["id"]
                if i in removed:
                    info = removed[i]
                    kept = metas[info["kept"]]
                    stats[info["reason"]] += 1
                    per_source[src][info["reason"]] += 1
                    if kept["source"] != src:
                        cross_source[f"{src}->{kept['source']}"] += 1
                    rw.write({"id": d["id"], "source": src, "source_url": d.get("source_url"), "stage": "dedup",
                              "reason": info["reason"], "kept_id": kept["id"], "kept_source": kept["source"],
                              "cluster_id": cluster_id, "character_count": d["character_count"],
                              "text_preview": d["text"][:300]})
                    continue
                leak = held.check(d["text"])
                if leak:
                    stats["heldout_meme_overlap"] += 1
                    per_source[src]["heldout_meme_overlap"] += 1
                    leak_records.append({"id": d["id"], "source": src, **leak})
                    rw.write({"id": d["id"], "source": src, "source_url": d.get("source_url"), "stage": "dedup",
                              "reason": "heldout_meme_overlap", "leak": leak, "cluster_id": cluster_id,
                              "character_count": d["character_count"], "text_preview": d["text"][:300]})
                    continue
                sm = short_idx.check(d["text"])
                if sm:
                    short_matches[sm["match"]] += 1
                if train_idx.check(d["text"]):
                    train_overlap += 1
                d["cluster_id"] = cluster_id
                d["group_id"] = group_id
                w.write(d)
                stats["kept"] += 1
                per_source[src]["kept"] += 1
        clusters_path = C.DEDUP_DIR / "clusters.jsonl"
        with C.JsonlWriter(clusters_path) as cw:
            for keep, members in sorted(near_clusters, key=lambda t: metas[t[0]]["id"]):
                cw.write({"cluster_id": metas[dup_uf.find(keep)]["id"], "kept_id": metas[keep]["id"],
                          "members": [metas[m]["id"] for m in members],
                          "sources": sorted({metas[m]["source"] for m in members})})
        if C.count_jsonl(out_path) != stats["kept"]:
            raise RuntimeError("dedup output count mismatch")
        group_sizes = Counter(Counter(metas[grp_uf.find(i)]["id"] for i in grp_uf.p).values())
        report = {
            "input_docs": n, "kept_docs": stats["kept"],
            "exact_duplicates_removed": stats["exact_duplicate"], "exact_duplicate_clusters": exact_clusters,
            "near_duplicates_removed": stats["near_duplicate"], "near_duplicate_clusters": len(near_clusters),
            "heldout_meme_overlap_removed": stats["heldout_meme_overlap"],
            "meme_train_overlap_docs_kept_reported_only": train_overlap,
            "heldout_short_phrase_matches_reported_only": dict(short_matches.most_common(30)),
            "heldout_short_phrase_match_docs": sum(short_matches.values()),
            "cross_source_duplicates": dict(cross_source),
            "lsh_candidate_pairs_compared": cand_pairs,
            "docs_with_minhash": len(sigs),
            "related_group_size_histogram": {str(k): v for k, v in sorted(group_sizes.items())},
            "per_source": {s: dict(c) for s, c in per_source.items()},
            "leakage_details": leak_records[:50],
            "leakage_index": {"heldout_memes": held.n_memes, "strings": held.n_strings},
            "params": cfg,
        }
    except BaseException as e:
        C.mark_stage("deduplicate", "failed", error=f"{type(e).__name__}: {e}")
        raise
    C.atomic_write_json(C.REPORTS_DIR / "dedup_report.json", report)
    C.mark_stage("deduplicate", "completed", report_file="data/pretraining/reports/dedup_report.json",
                 outputs=[C.file_fingerprint(out_path)])
    C.invalidate_after("deduplicate")
    print(f"[dedup] kept {report['kept_docs']}/{n}; exact={report['exact_duplicates_removed']} "
          f"near={report['near_duplicates_removed']} leakage={report['heldout_meme_overlap_removed']} "
          f"cross-source={report['cross_source_duplicates']}", flush=True)
    return report


if __name__ == "__main__":
    run()
