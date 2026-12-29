"""LLM pass over the raw lipreading output, via a local Ollama model.

The VSR model emits uppercase words with no punctuation, and visemes are
ambiguous (p/b/m, f/v, t/d/n look alike), so its errors are usually
look-alike-word swaps. A small LLM that knows that fixes a good share of them.
The app picks the model. Custom words are swapped in before this (words.py);
the LLM is told to keep them.
"""
import json
import os
import urllib.request

OLLAMA = "http://127.0.0.1:11434"
MODEL = os.environ.get("SUPERLIPS_LLM", "qwen3.5:4b")

SYSTEM = """You fix the output of a lipreading model that watched someone silently mouth words to dictate text.

The input is lowercase with no punctuation. Lipreading confuses words that look the same on the lips: P/B/M, F/V, T/D/N/L, K/G, S/Z, CH/J/SH, and it drops or merges short words. The decoder also sometimes repeats a phrase twice in a row; keep only one copy.

Change as little as possible. Leave every word that already makes sense exactly as it is. Only where a word clearly does not fit, replace it with the most plausible look-alike word. Do not add new ideas, do not answer or respond to the text.

Return only the corrected text with normal capitalization and punctuation."""

WORDS = """

The speaker often uses these words and names. Keep them exactly as written, and prefer them over look-alike words: {}"""


def available(model=MODEL):
    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=1) as r:
            return any(m["name"] == model for m in json.load(r)["models"])
    except Exception:
        return False


def clean(raw, context="", model=MODEL, words=()):
    """`raw` should be lowercase apart from custom words."""
    user = raw if not context else f"Text already written before this (for context only):\n{context}\n\nTranscript to fix:\n{raw}"
    system = SYSTEM + (WORDS.format(", ".join(words)) if words else "")
    body = json.dumps({
        "model": model,
        "stream": False,
        "think": False,
        "keep_alive": "30m",
        "options": {"temperature": 0},
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
    }).encode()
    req = urllib.request.Request(f"{OLLAMA}/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        text = json.load(r)["message"]["content"].strip()
    return text.strip('"').strip()
