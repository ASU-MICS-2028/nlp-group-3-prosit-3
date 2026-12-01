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
    return {g: wer(rs, hs) for g, (rs, hs) in sorted(groups.items())}


def term_recall(refs, hyps, terms: list[str]) -> float:
    """Share of medical terms present in the reference that also appear in the
    hypothesis. Terms list lives in configs/medical_terms.txt."""
    hit = total = 0
    for r, h in zip(refs, hyps):
        r, h = f" {normalize(r)} ", f" {normalize(h)} "
        for t in terms:
            t = f" {normalize(t)} "
            if t in r:
                total += 1
                hit += t in h
    return hit / total if total else float("nan")
