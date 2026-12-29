"""Custom words, applied before the LLM.

Lips show visemes, not letters, so DEX and Tex, or BOSTIC SIDE and Bostick
site, are the same thing to the model. A transcript word (or run of words)
whose letters reduce to the same lip shapes as a custom word is replaced with
it. This also works with the LLM off, and doesn't depend on a small LLM
noticing. It runs again on the LLM's output, which may have "fixed" a name.
"""
import re

# Letter groups that look alike on the lips. Digraphs are matched first.
_DIGRAPHS = [("ck", "k"), ("ch", "j"), ("sh", "j"), ("ph", "f"), ("th", "t"), ("qu", "kw")]
_CLASSES = {**dict.fromkeys("pbm", "p"), **dict.fromkeys("fv", "f"), **dict.fromkeys("tdnl", "t"),
            **dict.fromkeys("kgcq", "k"), **dict.fromkeys("szx", "s"), "j": "j"}


def key(text):
    """Viseme-ish spelling: look-alike letters merged, repeats collapsed, a final silent e dropped."""
    s = re.sub(r"[^a-z]", "", text.lower())
    if len(s) > 3 and s.endswith("e"):
        s = s[:-1]
    for a, b in _DIGRAPHS:
        s = s.replace(a, b)
    s = "".join(_CLASSES.get(c, c) for c in s)
    return re.sub(r"(.)\1+", r"\1", s)


def apply(raw, words):
    """Replaces look-alikes of `words` in space-separated `raw`, keeping punctuation around them."""
    if not words or not raw:
        return raw
    targets = {key(w): w for w in words if key(w)}
    longest = max(len(w.split()) for w in words) + 1  # a word can also be read as two
    tokens, out, i = raw.split(), [], 0
    while i < len(tokens):
        for n in range(min(longest, len(tokens) - i), 0, -1):
            w = targets.get(key("".join(tokens[i:i + n])))
            if w:
                lead = re.match(r"^\W*", tokens[i]).group()
                trail = re.search(r"\W*$", tokens[i + n - 1]).group()
                out.append(lead + w + trail)
                i += n
                break
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out)
