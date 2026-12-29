"""Combine complete transcripts. Scores from different beam searches have different scales."""

import math
from difflib import SequenceMatcher


def support(candidates):
    """Relative support within this short list, never a calibrated confidence score."""
    if not candidates:
        return {}
    peak = max(score for _, score in candidates)
    weights = {text: math.exp(score - peak) for text, score in candidates}
    total = sum(weights.values())
    return {text: weight / total for text, weight in weights.items()}


def combine(readings, visual):
    """Pool probability mass for matching strings, keeping the first pass on ties."""
    if not visual:
        return readings
    scores = support(readings)
    for text, weight in support(visual).items():
        scores[text] = scores.get(text, 0) + weight
    return sorted(
        [(text, math.log(weight / 2)) for text, weight in scores.items() if weight],
        key=lambda item: item[1],
        reverse=True,
    )


def prefer_vocabulary(candidates, vocabulary):
    """Break close ties in favor of whole custom phrases, with one capped bonus."""
    terms = {" " + " ".join(term.casefold().split()) + " " for term in vocabulary}

    def priority(item):
        text, score = item
        utterance = " " + text.casefold() + " "
        return score + (1.5 if any(term in utterance for term in terms) else 0)

    return sorted(candidates, key=priority, reverse=True)


def rank(reader, enc, cfg, log):
    count = 10 if cfg.second_pass else (8 if cfg.words else 3)
    ranked = reader.candidates(enc, count)
    if not ranked:
        return []
    original = ranked[0][0]
    if cfg.second_pass:
        # Keep latency down for unambiguous phrases. Don't skip a chance
        # to recover a requested term when the user supplied vocabulary.
        if cfg.words or support(ranked)[original] < 0.8:
            visual = reader.candidates(enc, count, visual_focus=True)
            ranked = combine(ranked, visual)
            if visual:
                log(f"Language pass  ·  {original}")
                log(f"Visual pass  ·  {visual[0][0]}")
                log("Combined ranking  ·  " + ranked[0][0])
        else:
            log("Dominant first reading  ·  skipped second pass")
    if cfg.words:
        biased = prefer_vocabulary(ranked, cfg.words)
        if biased[0][0] != ranked[0][0]:
            log("Custom vocabulary changed the top prediction")
        ranked = biased
    return [text for text, _ in ranked[:5]]


def differences(value, alternatives):
    """Word spans the other readings dispute, indexed in the displayed text."""
    words = value.casefold().split()
    changed = set()
    for option in alternatives:
        other = option.casefold().split()
        for tag, start, end, _, _ in SequenceMatcher(None, words, other, autojunk=False).get_opcodes():
            if tag in ("delete", "replace"):
                changed.update(range(start, end))
    return changed
