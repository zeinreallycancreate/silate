"""Auto-AVSR visual speech recognition (LRS3_V_WER19.1) with its subword LM."""

import os
import time

import numpy as np
import torch

from engine.fast_beam import BeamSearch
from engine.pipelines.model import AVSR

MODELS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
MODEL_FPS = 25.0
WEIGHTS = [f"{MODELS}/{m}/{f}" for m in ("vsr", "lm") for f in ("model.json", "model.pth")]


def models_present():
    return all(os.path.isfile(p) and os.path.getsize(p) > 0 for p in WEIGHTS)


def pick_device():
    want = os.environ.get("SUPERLIPS_DEVICE", "auto")
    if want != "auto":
        return want
    return "cuda" if torch.cuda.is_available() else "cpu"


def drop_repeats(words, min_n=3):
    """Remove a phrase repeated back to back ("I THINK IT'S X I THINK IT'S X"),
    a beam-search artifact on the tail of a clip, not something people say."""
    n = len(words) // 2
    while n >= min_n:
        for i in range(len(words) - 2 * n + 1):
            if words[i:i + n] == words[i + n:i + 2 * n]:
                return drop_repeats(words[:i + n] + words[i + 2 * n:], min_n)
        n -= 1
    return words


class VisualSpeech:
    """Encoder, decoder and LM run on `device`; CTC prefix scoring runs on the
    CPU (see fast_beam.py). 5 s of video decodes in ~0.7 s on an M2 Max."""

    def __init__(self, device=None, beam_size=None):
        self.device = device or pick_device()
        # Auto-AVSR's config uses 40; 30 gave identical output, faster. At 20
        # and below it starts looping phrases ("IT'S FAIR TO SAY IT'S FAIR...").
        beam = beam_size or int(os.environ.get("SUPERLIPS_BEAM", "30"))
        avsr = AVSR(
            "video",
            f"{MODELS}/vsr/model.pth", f"{MODELS}/vsr/model.json",
            f"{MODELS}/lm/model.pth", f"{MODELS}/lm/model.json",
            penalty=0.0, ctc_weight=0.1, lm_weight=0.3, beam_size=beam,
            device="cpu",
        )
        self.token_list = avsr.token_list
        self.ctc = avsr.model.ctc
        self.encoder = avsr.model.encoder.to(self.device).eval()
        self.search = BeamSearch(avsr.model, avsr.beam_search.full_scorers["lm"],
                                 beam=beam, ctc_weight=0.1, lm_weight=0.3, device=self.device)

    @staticmethod
    def to_tensor(rois, fps):
        """(T, 96, 96) uint8 at `fps` -> (1, T', 88, 88) normalised at 25 fps."""
        x = torch.from_numpy(np.ascontiguousarray(rois)).float()
        if fps and abs(fps - MODEL_FPS) > 0.5:
            n = max(1, int(round(len(x) * MODEL_FPS / fps)))
            x = x[torch.linspace(0, len(x) - 1, n).round().long()]
        x = x[:, 4:92, 4:92] / 255.0  # centre crop 88
        x = (x - 0.421) / 0.165
        return x.unsqueeze(0)

    @torch.no_grad()
    def encode(self, rois, fps):
        x = self.to_tensor(rois, fps).unsqueeze(0).to(self.device)  # (B=1, C=1, T, 88, 88)
        return self.encoder(x, None)[0].squeeze(0).cpu()

    def _text(self, ids):
        text = "".join(self.token_list[i] for i in ids).replace("\u2581", " ")
        return " ".join(drop_repeats(text.split()))

    def draft(self, enc, interrupted=None):
        """Small joint visual + language search. Yield immediately to final jobs."""
        return self._text(self.search(enc, draft=True, interrupted=interrupted)[0])

    def candidates(self, enc, count, *, visual_focus=False):
        """Return distinct hypotheses with their original joint search scores."""
        scored = self.search(enc, nbest=count, scored=True, visual_focus=visual_focus)
        texts = {}
        for ids, score in scored:
            texts.setdefault(self._text(ids), score)
        return list(texts.items())

    def decode(self, enc, nbest=1):
        """Best transcript, or with nbest > 1 a list of distinct alternatives, best first."""
        texts = [text for text, _ in self.candidates(enc, nbest)] or [""]
        return texts if nbest > 1 else texts[0]

    def __call__(self, rois, fps):
        t0 = time.perf_counter()
        text = self.decode(self.encode(rois, fps))
        return text, int((time.perf_counter() - t0) * 1000)

    def warm_up(self):
        rng = np.random.default_rng(0)
        self(rng.integers(0, 255, (50, 96, 96), dtype=np.uint8), MODEL_FPS)
