"""Error analysis for a Whisper run. Owner: Baseline & Evaluation Lead.

    python baselines/whisper/analyse_errors.py baselines/whisper/results/whisper-small-zeroshot-test

Reads predictions.jsonl and writes breakdown.json next to it, with metrics for:
- raw: every clip, as scored in the notebook;
- no_loops: without clips where Whisper got stuck repeating itself (a greedy-decoding failure);
- no_loops_no_spoken_punct: also removing punctuation the speaker read aloud ("full stop"),
  which the references write as symbols.
It also prints the counts used in the report's error analysis (section 5.1).
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter

from ayamra_asr import metrics
from ayamra_asr.data.text import normalize

SPOKEN_PUNCT = re.compile(
    r"\b(full stop|fullstop|comma|semicolon|semi colon|slash|colon|period|new line|next line|"
    r"open bracket|close bracket|bracket|hyphen|dash)\b", re.I)
KEYS = ["domain", "country", "gender", "age_group", "accent"]


def is_loop(r: dict) -> bool:
    """Hypothesis far longer than the reference and >80% repeated words."""
    ref, hyp = normalize(r["ref"]).split(), normalize(r["hyp"]).split()
    too_long = len(hyp) > 3 * max(1, len(ref)) + 5
    repeated = bool(hyp) and 1 - len(set(hyp)) / len(hyp) > 0.8
    return too_long and repeated


def summary(rows: list[dict], terms: list[str], strip_punct: bool = False) -> dict:
    refs = [r["ref"] for r in rows]
    hyps = [SPOKEN_PUNCT.sub(" ", r["hyp"]) if strip_punct else r["hyp"] for r in rows]
    metas = [{k: (r.get(k) or "unknown") for k in KEYS} for r in rows]
    out = {"n_clips": len(rows),
           "wer": round(metrics.wer(refs, hyps), 4),
           "cer": round(metrics.cer(refs, hyps), 4),
           "term_recall": round(metrics.term_recall(refs, hyps, terms), 4),
           "wer_by": {}}
    for k in KEYS:
        w, n = metrics.wer_by(refs, hyps, metas, k), Counter(m[k] for m in metas)
        out["wer_by"][k] = {g: {"wer": round(w[g], 4), "n": n[g]} for g in sorted(w, key=lambda g: -n[g])}
    return out


def main(run_dir: str) -> None:
    rows = [json.loads(line) for line in open(f"{run_dir}/predictions.jsonl") if line.strip()]
    terms = [t.strip() for t in open("configs/medical_terms.txt") if t.strip() and not t.startswith("#")]
    loops = [r for r in rows if is_loop(r)]
    clean = [r for r in rows if not is_loop(r)]

    report = {
        "raw": summary(rows, terms),
        "no_loops": summary(clean, terms),
        "no_loops_no_spoken_punct": summary(clean, terms, strip_punct=True),
        "patterns": {
            "repetition_loops": len(loops),
            "loop_share_of_word_errors": None,
            "hyps_with_spoken_punct": sum(bool(SPOKEN_PUNCT.search(r["hyp"])) and not SPOKEN_PUNCT.search(r["ref"]) for r in rows),
            "ref_mg_hyp_milligrams": sum(bool(re.search(r"\bmg\b", r["ref"], re.I)) and "milligram" in r["hyp"].lower() for r in rows),
            "refs_with_digits": sum(bool(re.search(r"\d", r["ref"])) for r in rows),
        },
    }
    digits = [r for r in rows if re.search(r"\d", r["ref"])]
    report["patterns"]["wer_refs_with_digits"] = round(metrics.wer([r["ref"] for r in digits], [r["hyp"] for r in digits]), 4)
    # Share of all word errors that come from the loop clips.
    ref_words = sum(len(normalize(r["ref"]).split()) for r in rows)
    all_err = report["raw"]["wer"] * ref_words
    clean_err = report["no_loops"]["wer"] * sum(len(normalize(r["ref"]).split()) for r in clean)
    report["patterns"]["loop_share_of_word_errors"] = round(1 - clean_err / all_err, 3)

    json.dump(report, open(f"{run_dir}/breakdown.json", "w"), indent=1)
    for name in ["raw", "no_loops", "no_loops_no_spoken_punct"]:
        s = report[name]
        print(f"{name:<26} n={s['n_clips']}  WER {s['wer']:.3f}  CER {s['cer']:.3f}  term recall {s['term_recall']:.3f}")
    print(json.dumps(report["patterns"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
