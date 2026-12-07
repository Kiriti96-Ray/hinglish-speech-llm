"""Evaluation metrics tailored for Hinglish code-switched Speech LLMs."""

from __future__ import annotations

import re
from typing import Sequence

from .data import contains_devanagari, contains_latin

_PUNCT_RE = re.compile(r"[^\w\s\u0900-\u097F]+", re.UNICODE)


def normalize_hinglish(text: str) -> str:
    """Lowercase ASCII tokens while preserving Devanagari Unicode characters."""
    cleaned = _PUNCT_RE.sub(" ", text.strip())
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def _levenshtein_ops(ref: Sequence[str], hyp: Sequence[str]) -> tuple[int, list[tuple[int, int]]]:
    """Return edit distance and aligned (ref_idx, hyp_idx) exact-match pairs."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    matched_pairs: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        if ref[i - 1] == hyp[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            matched_pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif dp[i][j] == dp[i - 1][j - 1] + 1:
            i -= 1
            j -= 1
        elif dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return dp[n][m], matched_pairs


def _word_lang_tag(word: str) -> str:
    has_hi = contains_devanagari(word)
    has_en = contains_latin(word)
    if has_hi and not has_en:
        return "hi"
    if has_en and not has_hi:
        return "en"
    return "other"


def compute_wer_cer(preds: Sequence[str], refs: Sequence[str]) -> tuple[float, float]:
    """Compute corpus-level WER and CER (uses jiwer when available, pure-Python fallback)."""
    norm_preds = [normalize_hinglish(p) for p in preds]
    norm_refs = [normalize_hinglish(r) for r in refs]

    try:
        import jiwer

        wer = float(jiwer.wer(norm_refs, norm_preds))
        cer = float(jiwer.cer(norm_refs, norm_preds))
        return wer, cer
    except ImportError:
        pass

    word_edits, word_total = 0, 0
    char_edits, char_total = 0, 0
    for pred, ref in zip(norm_preds, norm_refs):
        rw, pw = ref.split(), pred.split()
        d_w, _ = _levenshtein_ops(rw, pw)
        word_edits += d_w
        word_total += max(1, len(rw))

        rc, pc = list(ref), list(pred)
        d_c, _ = _levenshtein_ops(rc, pc)
        char_edits += d_c
        char_total += max(1, len(rc))

    return word_edits / max(1, word_total), char_edits / max(1, char_total)


def compute_switch_boundary_accuracy(preds: Sequence[str], refs: Sequence[str]) -> float:
    """Measure recall on words immediately before or after a Hindi <-> English switch."""
    total_boundary = 0
    matched_boundary = 0
    for pred, ref in zip(preds, refs):
        ref_words = normalize_hinglish(ref).split()
        hyp_words = normalize_hinglish(pred).split()
        if len(ref_words) < 2:
            continue
        tags = [_word_lang_tag(w) for w in ref_words]
        boundary_indices: set[int] = set()
        for idx in range(len(tags) - 1):
            if {tags[idx], tags[idx + 1]} == {"hi", "en"}:
                boundary_indices.add(idx)
                boundary_indices.add(idx + 1)

        if not boundary_indices:
            continue
        _, aligned = _levenshtein_ops(ref_words, hyp_words)
        matched_ref_indices = {ri for ri, _ in aligned}
        total_boundary += len(boundary_indices)
        matched_boundary += sum(1 for bi in boundary_indices if bi in matched_ref_indices)

    if total_boundary == 0:
        return 1.0
    return matched_boundary / total_boundary


def compute_english_term_recall(preds: Sequence[str], refs: Sequence[str]) -> float:
    """Measure recall of Latin/English words inside Hinglish references."""
    total_en = 0
    recalled_en = 0
    for pred, ref in zip(preds, refs):
        ref_en = [w for w in normalize_hinglish(ref).split() if _word_lang_tag(w) == "en"]
        if not ref_en:
            continue
        hyp_en_set = {w for w in normalize_hinglish(pred).split() if _word_lang_tag(w) == "en"}
        total_en += len(ref_en)
        recalled_en += sum(1 for w in ref_en if w in hyp_en_set)

    if total_en == 0:
        return 1.0
    return recalled_en / total_en


def compute_script_consistency(preds: Sequence[str], tasks: Sequence[str]) -> float:
    """Check whether generated output respects requested script formatting."""
    if not preds:
        return 1.0
    compliant = 0
    for pred, task in zip(preds, tasks):
        if task == "roman_asr":
            compliant += int(not contains_devanagari(pred))
        elif task == "en_translate":
            compliant += int(not contains_devanagari(pred))
        else:
            compliant += 1
    return compliant / len(preds)


def evaluate_predictions(
    preds: Sequence[str],
    refs: Sequence[str],
    tasks: Sequence[str],
) -> dict[str, float]:
    """Compute full Hinglish evaluation suite."""
    wer, cer = compute_wer_cer(preds, refs)
    return {
        "wer": wer,
        "cer": cer,
        "switch_boundary_acc": compute_switch_boundary_accuracy(preds, refs),
        "english_term_recall": compute_english_term_recall(preds, refs),
        "script_consistency": compute_script_consistency(preds, tasks),
        "num_samples": float(len(preds)),
    }
