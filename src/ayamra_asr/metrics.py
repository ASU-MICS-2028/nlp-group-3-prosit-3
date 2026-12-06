"""Evaluation metrics. Owner: Baseline & Evaluation Lead.

Always normalise both sides with the same `normalize()` so the RNN and the
Whisper baseline are scored identically.
"""

from __future__ import annotations

from collections import defaultdict

import jiwer

from .data.text import normalize


def wer(refs: list[str], hyps: list[str]) -> float:
    return jiwer.wer([normalize(r) for r in refs], [normalize(h) for h in hyps])


def cer(refs: list[str], hyps: list[str]) -> float:
    return jiwer.cer([normalize(r) for r in refs], [normalize(h) for h in hyps])


def wer_by(refs, hyps, metas, key: str) -> dict[str, float]:
    """WER per group, e.g. key="country", "domain", "accent" or "gender"."""
    groups = defaultdict(lambda: ([], []))
    for r, h, m in zip(refs, hyps, metas):
        groups[m.get(key, "unknown")][0].append(r)
        groups[m.get(key, "unknown")][1].append(h)
    # One WER per group, with the groups in alphabetical order.
    result = {}
    for g, (rs, hs) in sorted(groups.items()):
        result[g] = wer(rs, hs)
    return result


def term_recall(refs, hyps, terms: list[str]) -> float:
    """Share of medical terms present in the reference that also appear in the
    hypothesis. Terms list lives in configs/medical_terms.txt."""
    hit = 0    # terms found in both the reference and the hypothesis
    total = 0  # terms found in the reference
    for r, h in zip(refs, hyps):
        # Spaces on both ends, so " mg " only matches the whole word, not part of "mgs".
        r = f" {normalize(r)} "
        h = f" {normalize(h)} "
        for t in terms:
            t = f" {normalize(t)} "
            if t in r:
                total += 1
                if t in h:
                    hit += 1
    # No terms in any reference: recall is undefined, so return "not a number".
    if total:
        return hit / total
    else:
        return float("nan")
