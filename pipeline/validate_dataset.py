"""Validate the final built dataset files (run after build_mn_dataset.py).

    .venv/bin/python pipeline/validate_dataset.py
"""

import json
import re
import sys
from collections import Counter

from loc_common import ROOT, load_json, load_registry, load_source, read_jsonl

P = ROOT / "data/processed"
LINE_RE = re.compile(r"^<(INSTRUCTION|TOPIC|STYLE|TEMPLATE|CAPTION_[1-5])>(?: (.*))?$")


def parse_example(text):
    lines = text.rstrip("\n").split("\n")
    if lines[0] != "<BOS>" or lines[-1] != "<EOS>":
        raise ValueError("missing <BOS>/<EOS>")
    fields = []
    for line in lines[1:-1]:
        m = LINE_RE.match(line)
        if not m:
            raise ValueError(f"bad line {line[:60]!r}")
        fields.append((m.group(1), m.group(2) or ""))
    return fields


def main():
    errs = []
    src, _ = load_source()
    registry = load_registry()
    accepted = load_json(P / "memes_mn.json")
    accepted_jsonl, e = read_jsonl(P / "memes_mn.jsonl")
    errs += e
    rejected = load_json(P / "rejected.json")
    if accepted != accepted_jsonl:
        errs.append("memes_mn.json and memes_mn.jsonl differ")
    acc_ids = [r["id"] for r in accepted]
    rej_ids = [r["id"] for r in rejected]
    if len(set(acc_ids)) != len(acc_ids):
        errs.append("duplicate ids in memes_mn")
    if set(acc_ids) & set(rej_ids):
        errs.append("ids in both accepted and rejected")
    if set(acc_ids) | set(rej_ids) != set(src):
        errs.append(f"accounting mismatch: {len(set(src) - set(acc_ids) - set(rej_ids))} source ids unaccounted")
    if any(not r["accepted"] for r in accepted):
        errs.append("rejected record inside memes_mn")
    if any(r["accepted"] for r in rejected):
        errs.append("accepted record inside rejected.json")
    if any(not r.get("reason") or not r.get("reason_detail") for r in rejected):
        errs.append("rejected record without reason/reason_detail")
    for r in rejected:
        s = src[r["id"]]
        if r["captions"] != s["captions"] or r["source_url"] != s["source_url"] or r["license"] != s["license"]:
            errs.append(f"{r['id']}: rejected record lost source metadata")

    splits, groups = {}, {}
    acc_by_id = {r["id"]: r for r in accepted}
    for name in ("train", "val", "test"):
        recs, e = read_jsonl(P / f"{name}.jsonl")
        errs += e
        splits[name] = recs
        txt = (ROOT / f"data/{name}.txt").read_text(encoding="utf-8")
        if txt != "\n".join(r["text"] for r in recs):
            errs.append(f"data/{name}.txt does not match {name}.jsonl")
        for r in recs:
            if r["id"] not in acc_by_id:
                errs.append(f"{name}: {r['id']} not an accepted record")
                continue
            groups.setdefault(r["group_id"], set()).add(name)
            if r["prompt"] + r["completion"] != r["text"]:
                errs.append(f"{r['id']}: prompt+completion != text")
            if "<CAPTION_" in r["prompt"] or "<TEMPLATE>" in r["prompt"]:
                errs.append(f"{r['id']}: template/captions leaked into prompt")
            try:
                f = parse_example(r["text"])
            except ValueError as ex:
                errs.append(f"{r['id']}: {ex}")
                continue
            keys = [k for k, _ in f]
            n = registry[r["template_id"]]["caption_count"]
            want = ["INSTRUCTION", "TOPIC", "STYLE", "TEMPLATE"] + [f"CAPTION_{i}" for i in range(1, n + 1)]
            if keys != want:
                errs.append(f"{r['id']}: marker sequence {keys} != {want}")
            vals = dict(f)
            if vals["TEMPLATE"] != r["template_id"] or [vals[f"CAPTION_{i}"] for i in range(1, n + 1)] != [
                " ".join(c.split()) for c in acc_by_id[r["id"]]["captions_mn"]
            ]:
                errs.append(f"{r['id']}: text content differs from record")
    all_split_ids = [r["id"] for recs in splits.values() for r in recs]
    if sorted(all_split_ids) != sorted(acc_ids):
        errs.append("splits do not partition memes_mn exactly")
    leaks = [g for g, s in groups.items() if len(s) > 1]
    if leaks:
        errs.append(f"{len(leaks)} leakage groups span several splits")
    rr, _ = read_jsonl(P / "memes_mn_renderer_ready.jsonl")
    if [r["id"] for r in rr] != [r["id"] for r in accepted if r["renderer_ready"]]:
        errs.append("renderer-ready subset mismatch")

    sizes = {k: len(v) for k, v in splits.items()}
    print(json.dumps({"accepted": len(accepted), "rejected": len(rejected), **sizes,
                      "renderer_ready": len(rr), "errors": len(errs)}))
    for e in errs[:30]:
        print("ERROR", e)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
