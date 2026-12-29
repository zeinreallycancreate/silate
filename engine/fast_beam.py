"""Batched joint CTC/attention + LM beam search for the Auto-AVSR model.

Same scoring as espnet's BatchBeamSearch with Auto-AVSR's settings:

    score = 0.9 * decoder + 0.1 * CTC prefix + 0.3 * LM

with CTC scored only on the decoder's top 1.5 x beam tokens per hypothesis.
espnet spends nearly all its time on per-hypothesis Python bookkeeping and a
per-frame Python loop in the CTC prefix scorer. Here every step is a fixed
handful of tensor ops:

- CTC prefix probabilities are linear recurrences over frames, so they are
  solved in closed form with cumsum/logcumsumexp rather than looped.
- Cross-attention keys/values of the encoder output are computed once per
  utterance, not once per hypothesis per step.
- Search stops as soon as no running hypothesis can beat the best finished one.
  This is exact: every score term is a log-probability, so adding tokens can
  only lower a score.
"""
import copy
import math

import torch

from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask

NEG = -1e10  # log(0) stand-in that stays finite under arithmetic


def _shared_memory_attention(att):
    """Make a decoder layer's src_attn accept a batch-1 memory and broadcast it
    across hypotheses, caching the key/value projections per memory tensor."""
    def forward(query, key, value, mask, rtn_attn=False):
        if att._kv_for is not key:
            k = att.linear_k(key).view(1, -1, att.h, att.d_k).transpose(1, 2)
            v = att.linear_v(value).view(1, -1, att.h, att.d_k).transpose(1, 2)
            att._kv, att._kv_for = (k, v), key
        k, v = att._kv
        n = query.size(0)
        q = att.linear_q(query).view(n, -1, att.h, att.d_k).transpose(1, 2)
        p = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(att.d_k), dim=-1)
        x = (p @ v).transpose(1, 2).reshape(n, -1, att.h * att.d_k)
        return att.linear_out(x)
    att._kv_for = None
    att.forward = forward


class CTCPrefix:
    """Vectorised CTC prefix scoring (Watanabe et al. 2017, Alg. 2).

    State per hypothesis: r (T, 2) = log P(prefix ends at t, last symbol is
    non-blank / blank), and psi = log P(prefix is a prefix of the output)."""

    def __init__(self, logp, blank, eos):
        self.x = logp.double()                      # (T, V)
        self.blank, self.eos = blank, eos
        self.xb = self.x[:, blank]                  # (T,)
        self.Cb = torch.cumsum(self.xb, 0)          # cumulative blank log-probs

    def initial(self):
        r = torch.full((self.x.size(0), 2), NEG, dtype=torch.float64)
        r[:, 1] = self.Cb
        return r.unsqueeze(0), torch.zeros(1, dtype=torch.float64)

    def score(self, r, last, cand, first_step):
        """r: (N, T, 2) prefix states; last: (N,) last token of each prefix;
        cand: (N, K) candidate tokens. Returns new r (N, K, T, 2), psi (N, K)."""
        T = self.x.size(0)
        N, K = cand.shape
        xc = self.x[:, cand].permute(1, 2, 0)       # (N, K, T)
        r_sum = torch.logaddexp(r[..., 0], r[..., 1]).unsqueeze(1)  # (N, 1, T)
        # phi: prob of the prefix having ended by t such that c can follow;
        # a repeated symbol needs a blank in between.
        phi = torch.where((cand == last.unsqueeze(1)).unsqueeze(-1),
                          r[..., 1].unsqueeze(1), r_sum)            # (N, K, T)

        # r_n[t] = x_c[t] + logaddexp(r_n[t-1], phi[t-1]); r_n[0] = x_c[0] iff empty prefix
        p_prev = torch.cat([torch.full((N, K, 1), 0.0 if first_step else NEG, dtype=torch.float64),
                            phi[..., :-1]], -1)                      # p[t-1], with p[-1] = start
        C = torch.cumsum(xc, -1)
        C_prev = torch.cat([torch.zeros(N, K, 1, dtype=torch.float64), C[..., :-1]], -1)
        rn = C + torch.logcumsumexp(p_prev - C_prev, -1)

        # r_b[t] = x_blank[t] + logaddexp(r_n[t-1], r_b[t-1]); r_b[0] = 0 prob
        Cb = self.Cb.view(1, 1, T)
        Cb_prev = torch.cat([torch.zeros(1, 1, 1, dtype=torch.float64), Cb[..., :-1]], -1)
        a_prev = torch.cat([torch.full((N, K, 1), NEG, dtype=torch.float64), rn[..., :-1]], -1)
        rb = Cb + torch.logcumsumexp(a_prev - Cb_prev, -1)

        # psi = sum over the frame where c is first emitted
        psi = torch.logsumexp(p_prev + xc, -1)                       # (N, K)
        is_eos = cand == self.eos
        if is_eos.any():
            psi = torch.where(is_eos, r_sum[:, :, -1].expand(N, K), psi)
        psi = torch.where(cand == self.blank, torch.full_like(psi, NEG), psi)
        return torch.stack([rn, rb], -1), psi


class BeamSearch:
    """The decoder and LM run on `device`; CTC scoring stays on the CPU in
    float64 (MPS has no float64, and the recurrences need the precision)."""

    def __init__(self, e2e, lm, beam=30, ctc_weight=0.1, lm_weight=0.3, pre_beam_ratio=1.5, device="cpu"):
        self.ctc_lo = e2e.ctc
        self.decoder = copy.deepcopy(e2e.decoder).to(device).eval() if device != "cpu" else e2e.decoder
        self.lm = copy.deepcopy(lm).to(device).eval() if device != "cpu" else lm
        self.device = device
        self.beam, self.ctc_w, self.lm_w = beam, ctc_weight, lm_weight
        self.pre_beam = int(pre_beam_ratio * beam)
        self.sos = self.eos = e2e.odim - 1
        self.blank = 0
        for layer in self.decoder.decoders:
            _shared_memory_attention(layer.src_attn)

    def _lm_step(self, ys, cache):
        mask = (ys != 0).unsqueeze(-2) & subsequent_mask(ys.size(1), device=ys.device).unsqueeze(0)
        h, _, cache = self.lm.encoder.forward_one_step(self.lm.embed(ys), mask, cache=cache)
        return self.lm.decoder(h[:, -1]).log_softmax(-1), cache

    @torch.no_grad()
    def __call__(self, enc, nbest=1, *, draft=False, interrupted=None, scored=False, visual_focus=False):
        """enc: (T, D) encoder output, on CPU. Returns up to `nbest` distinct
        token id lists, best first. Searching stops once no running hypothesis
        can still make the top `nbest`, so the best one is the same either way."""
        beam = min(4, self.beam) if draft else self.beam
        pre_beam = min(6, self.pre_beam) if draft else self.pre_beam
        # Reuse the same encoder output and weights, but give frame-level
        # evidence more influence in a second, independent search.
        ctc_w, lm_w = (0.3, 0.1) if visual_focus else (self.ctc_w, self.lm_w)
        T, dev = enc.size(0), self.device
        ctc = CTCPrefix(self.ctc_lo.log_softmax(enc.unsqueeze(0))[0], self.blank, self.eos)
        memory = enc.unsqueeze(0).to(dev)

        ys = torch.full((1, 1), self.sos, dtype=torch.long, device=dev)
        score = torch.zeros(1, dtype=torch.float64)
        ctc_r, ctc_psi = ctc.initial()
        dec_cache = lm_cache = None
        ended_hyps = {}  # token tuple -> best score

        def bar():  # score a running hypothesis must beat to still matter
            if len(ended_hyps) < nbest:
                return -math.inf
            return sorted(ended_hyps.values(), reverse=True)[nbest - 1]

        for step in range(T):
            if interrupted and interrupted():
                return [[]]
            n = ys.size(0)
            dec_lp, dec_cache = self.decoder.forward_one_step(
                ys, subsequent_mask(ys.size(1), device=dev).unsqueeze(0), memory, cache=dec_cache)
            lm_lp, lm_cache = self._lm_step(ys, lm_cache)

            cand = torch.topk(dec_lp, pre_beam, dim=-1).indices          # (n, K)
            if step == T - 1:                                                 # out of frames: end here
                cand = torch.full((n, 1), self.eos, dtype=torch.long, device=dev)
            dec_c, lm_c = dec_lp.gather(1, cand).cpu().double(), lm_lp.gather(1, cand).cpu().double()
            cand = cand.cpu()
            new_r, new_psi = ctc.score(ctc_r, ys[:, -1].cpu(), cand, first_step=step == 0)
            total = (score.unsqueeze(1) + (1 - ctc_w) * dec_c
                     + ctc_w * (new_psi - ctc_psi.unsqueeze(1)) + lm_w * lm_c)  # (n, K)

            top = torch.topk(total.view(-1), min(beam, total.numel()))
            hyp, k = top.indices // cand.size(1), top.indices % cand.size(1)
            tok = cand[hyp, k]

            ended = tok == self.eos
            for i in ended.nonzero().flatten().tolist():
                key = tuple(ys[int(hyp[i]), 1:].tolist())
                ended_hyps[key] = max(ended_hyps.get(key, -math.inf), float(top.values[i]))
            keep = ~ended
            if not keep.any() or float(top.values[keep].max()) < bar():
                break
            hyp, k, tok = hyp[keep], k[keep], tok[keep]
            score = top.values[keep]
            ctc_r, ctc_psi = new_r[hyp, k], new_psi[hyp, k]
            hyp_d = hyp.to(dev)
            ys = torch.cat([ys[hyp_d], tok.to(dev).unsqueeze(1)], 1)
            dec_cache = [c[hyp_d] for c in dec_cache]
            lm_cache = [c[hyp_d] for c in lm_cache]

        ranked = sorted(ended_hyps.items(), key=lambda kv: -kv[1])[:nbest]
        if scored:
            return [(list(ids), score) for ids, score in ranked]
        return [list(k) for k, _ in ranked] or [[]]
