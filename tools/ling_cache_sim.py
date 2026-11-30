#!/usr/bin/env python3
"""Offline simulator of maya-ling's VRAM expert cache (part L): replays routing against placement policies.

Only *where* an expert is computed changes between policies (VRAM slot or CPU lane), never what is computed, so a
policy is judged by placement numbers alone: decode hit rate, promotions per token, PCIe and RAM bytes per token.

Input, one of:
  --trace FILE     a routing trace written by the engine with LING_TRACE=FILE (part H, format "LNGTRC01"): every
                   position's 8 experts per MoE layer plus the engine's own resident bits.  With a trace the engine's
                   measured hit rate is known (the bits), and --validate checks the "today" policy against it.
  --synth          a synthetic agent session drawn from an expert profile (LNGP): per request a prompt in prefill
                   calls (cuts every 16384 tokens, a 512-token tail call, like the serve loop) and a decode.  The
                   routing drifts per request/document/chunk around the profile; see synth().  It is a model, not a
                   measurement: rank policies on it, then confirm on a real trace.

Policies (each mirrors one engine option, defaults = the engine today):
  warm_min   --warm-min-tokens N  a prefill call below N tokens does not re-rank the cache (counts carry over)
  blend      --warm-blend a       re-rank by a*prompt share + (1-a)*decode score share; residents win ties
  hyst       --promo-hyst g       a CPU-lane promotion needs score(best) > g * score(victim) + m
  margin     --promo-margin m     (Strata's --adapt-min-gain is this additive m = 1.5 on its decayed counts)
  decay      --promo-decay d      the lane's per-token score decay
  budget     --promo-budget n     promotions per token over all layers
  pending    --promo-pending k    promotions in flight per layer
plus the engine's --no-promo (static placement) and --onepass-cuts (one warm per request, part K).

The engine model (src/ling/ling_model.cu, functions named because lines move):
  ffn_moe_decode / _win, CPU-lane layers: score *= d^W, +1 per routed occurrence; if this layer routed something to
    the CPU lane, has no promotion in flight and the token budget is left: best = the highest-scored lane expert,
    victim = the lowest-scored resident not routed now; best > victim -> the victim leaves at once, best is resident
    from the next token (the copy runs on s_copy meanwhile).
  ffn_moe_decode, GPU-fetch layers (mixed gate/up types: 8-11): fetch_resolve_fast_kernel admits every miss whose
    decayed score beats the coldest unrouted resident, in score order, until one does not.
  ffn_moe_prefill_macro, last macro block of every prefill call: pf_counts (halved per macro block) rank the experts,
    the top n_res become resident, score = min(8, 1.5 * count / count of the n_res-th), pf_counts reset.

Usage:
  python3 tools/ling_cache_sim.py --synth --profile data/expert-profile-ling32.bin
  python3 tools/ling_cache_sim.py --trace /tmp/ling.trace --profile <the run's --profile> --validate
  python3 tools/ling_cache_sim.py --selftest
"""
import argparse
import math
import struct
import sys

import numpy as np

TRUNK_DENSE = 2          # Ling 3.2 air: blk.0-1 dense, blk.2-41 MoE
TRUNK_LAYERS = 42
FETCH_LAYERS = (8, 9, 10, 11)    # mixed gate/up types -> GPU-fetch path (blk numbers)
MB = {**{l: 2.350 for l in (2, 3, 4, 5, 6, 7, 16, 41)}, 8: 2.442, 9: 2.642, 10: 2.642, 11: 2.642,
      **{l: 2.534 for l in (12, 29, 32, 35, 36, 38, 40)}}


def blob_mb(blk):
    return MB.get(blk, 2.734)


# ------------------------------------------------------------------ inputs

def load_profile(path):
    b = open(path, 'rb').read()
    magic, ver, nl, ne = struct.unpack('<4sIII', b[:16])
    if magic != b'LNGP' or ver != 1:
        raise SystemExit(f'{path}: not an LNGP v1 profile')
    return np.frombuffer(b[16:16 + 4 * nl * ne], dtype='<u4').reshape(nl, ne).astype(np.float64)


class Session:
    """A replayable sequence of events: ('pf', counts[L,E] int64, ntok) or ('dec', ids[W,L,8], pos0)."""

    def __init__(self, n_layers, n_expert, n_used, slots, blob, profile_rows=None):
        self.n_layers, self.n_expert, self.n_used = n_layers, n_expert, n_used
        self.slots = list(slots)
        self.blob = list(blob)            # bytes per expert, per layer
        self.events = []
        self.engine_hits = 0              # from the trace's resident bits (decode rows only)
        self.engine_picks = 0
        self.engine_layer_hits = np.zeros(n_layers)
        self.engine_layer_picks = np.zeros(n_layers)
        self.decode_tokens = 0


def read_trace(path, pf_cut=16384, pf_tail=512, onepass=False):
    with open(path, 'rb') as f:
        fix = f.read(48)
        if fix[:8] != b'LNGTRC01':
            raise SystemExit(f'{path}: not a ling routing trace')
        ver, hb, nl, nd, ne, nu, rb, flags = struct.unpack('<8I', fix[8:40])
        rest = f.read(hb - 48)
        slots = struct.unpack(f'<{nl}i', rest[:4 * nl])
        blob = struct.unpack(f'<{nl}I', rest[4 * nl:8 * nl])
        raw = np.frombuffer(f.read(), dtype=np.uint8)
    n = len(raw) // rb
    raw = raw[:n * rb].reshape(n, rb)
    pos = raw[:, 0:4].copy().view('<u4').ravel()
    win = raw[:, 4:6].copy().view('<u2').ravel()
    phase = raw[:, 6]
    body = raw[:, 8:].copy().view('<u2').reshape(n, nl, nu + 1)
    ids = body[:, :, :nu].astype(np.int32)
    mask = body[:, :, nu]
    s = Session(nl, ne, nu, slots, blob)
    s.dense_lead = nd
    i = 0
    while i < n:
        if phase[i] == 0:                                  # a prefill run -> calls
            j = i
            while j + 1 < n and phase[j + 1] == 0 and pos[j + 1] == pos[j] + 1:
                j += 1
            run_pos = pos[i:j + 1]
            # the serve loop's calls: cuts at multiples of pf_cut, the last pf_tail tokens alone
            bounds = [0]
            if not onepass:
                for k in range(1, len(run_pos)):
                    if run_pos[k] % pf_cut == 0:
                        bounds.append(k)
                if len(run_pos) > pf_tail and pf_tail > 0:
                    t = len(run_pos) - pf_tail
                    if t not in bounds:
                        bounds.append(t)
                bounds.sort()
            bounds.append(len(run_pos))
            for a, b in zip(bounds[:-1], bounds[1:]):
                seg = ids[i + a:i + b]
                cnt = np.zeros((nl, ne), np.int64)
                for L in range(nl):
                    v = seg[:, L, :].ravel()
                    v = v[v < ne]
                    cnt[L] = np.bincount(v, minlength=ne)
                s.events.append(('pf', cnt, b - a))
            i = j + 1
        else:                                              # decode / draft rows -> windows by win
            j = i
            while j + 1 < n and phase[j + 1] != 0 and win[j + 1] == win[i]:
                j += 1
            w = ids[i:j + 1]
            s.events.append(('dec', w, int(pos[i])))
            for r in range(i, j + 1):
                for L in range(nl):
                    if ids[r, L, 0] >= ne:
                        continue
                    h = bin(int(mask[r, L])).count('1')
                    s.engine_hits += h
                    s.engine_picks += nu
                    s.engine_layer_hits[L] += h
                    s.engine_layer_picks[L] += nu
            i = j + 1
    s.decode_tokens = sum(1 for e in s.events if e[0] == 'dec')
    return s


def synth(prof_true, slots, seed=1, n_req=48, sig_topic=0.9, rho=0.7, sig_doc=0.5, sig_chunk=0.35,
          sig_pstyle=0.6, chunk=64, onepass=False, pf_cut=16384, pf_tail=512):
    """An agent session: requests with a prompt (tool output / documents) and a decode (reasoning / tool calls).

    Routing of a position: experts drawn without replacement (Gumbel top-8) from
        p ~ profile[L] * topic_r * (prompt: doc * pstyle | decode: chunk)
    log topic_r follows an AR(1) across requests (rho: the agent stays on its documents), doc and chunk are
    fresh lognormal factors per document / per `chunk` decode tokens, pstyle is a fixed prompt-vs-decode style
    (the profile was counted on decode only).  Prompt counts are multinomial (8 picks per token).
    """
    rng = np.random.default_rng(seed)
    nl, ne = prof_true.shape
    base = np.log(prof_true + 0.5) - np.log(prof_true.sum(1, keepdims=True) + 0.5 * ne)
    blob = [int(blob_mb(L + TRUNK_DENSE) * 1e6) for L in range(nl)]
    s = Session(nl, ne, 8, slots, blob)
    s.dense_lead = TRUNK_DENSE
    pstyle = rng.normal(0, sig_pstyle, (nl, ne))
    topic = rng.normal(0, sig_topic, (nl, ne))
    for r in range(n_req):
        topic = rho * topic + math.sqrt(1 - rho * rho) * rng.normal(0, sig_topic, (nl, ne))
        # prompt: first request long (system + task), later tool results; lengths like a measured agent session
        if r == 0:
            n_pf = int(rng.integers(12000, 40000))
        else:
            n_pf = int(np.clip(rng.lognormal(math.log(2500), 1.0), 200, 30000))
        doc = rng.normal(0, sig_doc, (nl, ne))
        lp = base + topic + doc + pstyle
        pp = np.exp(lp - lp.max(1, keepdims=True))
        pp /= pp.sum(1, keepdims=True)
        sizes = []
        if onepass:
            sizes = [n_pf]
        else:
            rem = n_pf
            head = n_pf - pf_tail if n_pf > pf_tail else n_pf
            while head > 0:
                k = min(pf_cut, head)
                sizes.append(k)
                head -= k
            if n_pf > pf_tail:
                sizes.append(pf_tail)
        for k in sizes:
            cnt = np.stack([rng.multinomial(8 * k, pp[L]) for L in range(nl)]).astype(np.int64)
            s.events.append(('pf', cnt, k))
        n_dec = int(np.clip(rng.lognormal(math.log(350), 0.9), 16, 3500))
        t = 0
        while t < n_dec:
            m = min(chunk, n_dec - t)
            ch = rng.normal(0, sig_chunk, (nl, ne))
            ld = base + topic + ch
            g = rng.gumbel(size=(m, nl, ne)) + ld[None]
            top = np.argpartition(-g, 8, axis=2)[:, :, :8].astype(np.int32)
            for q in range(m):
                s.events.append(('dec', top[q:q + 1], 0))
            t += m
    s.decode_tokens = sum(1 for e in s.events if e[0] == 'dec')
    return s


# ------------------------------------------------------------------ the engine model

class Policy:
    def __init__(self, name, no_promo=False, warm=True, warm_min=0, blend=1.0, hyst=1.0, margin=0.0, decay=0.98,
                 budget=32, pending=1, rounds=0, round_swaps=0, fetch_adapt=True):
        self.name, self.no_promo, self.warm, self.warm_min, self.blend = name, no_promo, warm, warm_min, blend
        self.hyst, self.margin, self.decay, self.budget, self.pending = hyst, margin, decay, budget, pending
        self.rounds, self.round_swaps, self.fetch_adapt = rounds, round_swaps, fetch_adapt


def initial_placement(prof_rows, n_res, ne):
    """sys::plan_expert_slots: stable sort by profile count (a zero row keeps experts 0..n_res-1)."""
    if prof_rows is None:
        order = np.arange(ne)
        sc = np.zeros(ne)
    else:
        order = np.argsort(-prof_rows, kind='stable')
        mx = max(1.0, prof_rows.max())
        sc = 4.0 * prof_rows / mx
    res = np.zeros(ne, bool)
    res[order[:n_res]] = True
    return res, sc.astype(np.float64)


def warm_rank(pf, res, score, n_res, blend):
    """The warm's new resident set and scores (mirrors ling_cache_policy.hpp warm_plan)."""
    ne = len(pf)
    ids = np.arange(ne)
    if blend >= 1.0:
        key = pf.astype(np.float64)
    else:
        ps = pf.sum()
        ss = score.sum()
        key = blend * (pf / ps if ps > 0 else 0.0) + (1.0 - blend) * (score / ss if ss > 0 else 0.0)
    order = np.lexsort((ids, ~res, -key))      # key desc, residents first, id asc
    want = np.zeros(ne, bool)
    want[order[:n_res]] = True
    ref = max(1.0, float(pf[order[n_res - 1]]))
    wsc = np.minimum(8.0, 1.5 * pf / ref)
    new_score = wsc if blend >= 1.0 else blend * wsc + (1.0 - blend) * score
    return want, new_score


def simulate(s, pol, prof_place=None, fetch_layers=None, trunk=None, warm_scored=False):
    nl, ne, nu = s.n_layers, s.n_expert, s.n_used
    nd = getattr(s, 'dense_lead', TRUNK_DENSE)
    trunk = trunk if trunk is not None else min(nl, TRUNK_LAYERS - nd)
    fetch = set(fetch_layers if fetch_layers is not None else [b - nd for b in FETCH_LAYERS])
    res, score, pfc, pend = [], [], [], []
    for L in range(nl):
        n_res = max(0, min(int(s.slots[L]), ne))
        r, sc = initial_placement(prof_place[L] if prof_place is not None and L < len(prof_place) else None,
                                  n_res, ne)
        res.append(r)
        score.append(sc)
        pfc.append(np.zeros(ne, np.int64))
        pend.append([])
    st = dict(hits=0, picks=0, promos=0, pcie=0.0, ram=0.0, warm_bytes=0.0, warms=0, tokens=0,
              layer_hits=np.zeros(nl), layer_picks=np.zeros(nl))
    dec_pow_cache = {}
    tok_index = 0
    for ev in s.events:
        if ev[0] == 'pf':
            cnt, ntok = ev[1], ev[2]
            for L in range(nl):
                for e in pend[L]:
                    res[L][e] = True
                pend[L] = []
                pfc[L] >>= 1
                pfc[L] += cnt[L]
            if pol.no_promo or not pol.warm or ntok < pol.warm_min:
                continue
            st['warms'] += 1
            for L in range(nl):
                n_res = int(res[L].sum())
                if n_res <= 0 or n_res >= ne or pfc[L].max() == 0:
                    continue
                want, nsc = warm_rank(pfc[L], res[L], score[L], n_res, pol.blend)
                st['warm_bytes'] += float((want & ~res[L]).sum()) * s.blob[L]
                res[L] = want
                score[L] = nsc
                pfc[L][:] = 0
            continue
        # ---- one decode window (W positions)
        w = ev[1]
        W = w.shape[0]
        pos = ev[2] if ev[2] else tok_index
        st['tokens'] += W
        budget = 0 if pol.no_promo else pol.budget
        rr = nd + ((pos * 7) % max(1, TRUNK_LAYERS - nd))
        if W not in dec_pow_cache:
            dec_pow_cache[W] = pol.decay ** W
        dpw = dec_pow_cache[W]
        for L in range(nl):
            ids = w[:, L, :].ravel()
            if ids[0] >= ne:
                continue
            r = res[L]
            n_res = int(r.sum()) + len(pend[L])
            # promotions issued last token are resident now
            for e in pend[L]:
                r[e] = True
            pend[L] = []
            hit = r[ids]
            h = int(hit.sum())
            st['hits'] += h
            st['picks'] += len(ids)
            st['layer_hits'][L] += h
            st['layer_picks'][L] += len(ids)
            miss = ids[~hit]
            st['ram'] += float(len(miss)) * s.blob[L]
            sc = score[L]
            if n_res <= 0 or n_res >= ne:
                continue
            if L in fetch:
                # fetch_resolve_fast_kernel: every miss crosses PCIe (slot, staging or zero copy)
                st['pcie'] += float(len(miss)) * s.blob[L]
                if pol.no_promo or not pol.fetch_adapt:
                    continue
                cnt = np.bincount(ids, minlength=ne)
                sc *= (pol.decay if W == 1 else dpw)
                sc += cnt
                mu = np.unique(miss)
                if len(mu) == 0:
                    continue
                order = mu[np.lexsort((mu, -sc[mu]))]
                cand = r & (cnt == 0)
                for m in order:
                    if not cand.any():
                        break
                    cv = np.where(cand, sc, np.inf)
                    v = int(np.argmin(cv))
                    if sc[m] > cv[v]:
                        r[v] = False
                        cand[v] = False
                        r[m] = True
                    else:
                        break
                continue
            # CPU-lane layer
            sc *= dpw
            if W == 1:
                sc[ids] += 1.0              # 8 distinct experts per position
            else:
                np.add.at(sc, ids, 1.0)
            if L >= trunk or budget <= 0 or len(miss) == 0:
                continue
            il = L + nd
            if (il - rr + TRUNK_LAYERS) % TRUNK_LAYERS >= TRUNK_LAYERS - 2:
                continue
            if pol.rounds > 0:
                continue
            active = np.zeros(ne, bool)
            active[ids] = True
            cand_v = r & ~active
            seen = []
            for _ in range(pol.pending):
                if budget <= 0:
                    break
                best, best_s = -1, -1.0
                for e in miss:              # first occurrence wins a tie, like the engine's loop
                    e = int(e)
                    if e in seen:
                        continue
                    if sc[e] > best_s:
                        best_s, best = sc[e], e
                if best < 0 or not cand_v.any():
                    break
                cv = np.where(cand_v, sc, np.inf)
                v = int(np.argmin(cv))
                if not (best_s > pol.hyst * cv[v] + pol.margin):
                    break
                r[v] = False
                cand_v[v] = False
                pend[L].append(best)
                seen.append(best)
                budget -= 1
                st['promos'] += 1
                st['pcie'] += s.blob[L]
                st['ram'] += s.blob[L]
        # Strata-like rounds: every `rounds` tokens swap up to round_swaps pairs (best non-resident vs worst
        # resident, gain >= hyst) over all lane layers (reference only, not an engine option)
        tok_index += W
        if pol.rounds > 0 and not pol.no_promo and tok_index % pol.rounds == 0:
            swaps = pol.round_swaps
            gains = []
            for L in range(min(nl, trunk)):
                if L in fetch:
                    continue
                r = res[L]
                n_res = int(r.sum())
                if n_res <= 0 or n_res >= ne:
                    continue
                sc = score[L]
                nr = np.where(~r)[0]
                rs = np.where(r)[0]
                k = min(16, len(nr), len(rs))
                bn = nr[np.argsort(-sc[nr])[:k]]
                wr = rs[np.argsort(sc[rs])[:k]]
                for a, b in zip(bn, wr):
                    if sc[a] > pol.hyst * sc[b] + pol.margin and sc[a] > 0:
                        gains.append((sc[a] - sc[b], L, int(a), int(b)))
            gains.sort(reverse=True)
            for g, L, a, b in gains[:swaps]:
                if res[L][a] or not res[L][b]:
                    continue
                res[L][b] = False
                res[L][a] = True
                st['promos'] += 1
                st['pcie'] += s.blob[L]
                st['ram'] += s.blob[L]
    return st


def summarize(st):
    t = max(1, st['tokens'])
    return dict(hit=100.0 * st['hits'] / max(1, st['picks']), promo_tok=st['promos'] / t,
                pcie_mb_tok=st['pcie'] / t / 1e6, ram_mb_tok=st['ram'] / t / 1e6,
                warm_mb_tok=st['warm_bytes'] / t / 1e6, warms=st['warms'])


PRESETS = {
    'static': dict(no_promo=True),
    'today': dict(),
    'warm_off': dict(warm=False),
    'warm_min2k': dict(warm_min=2048),
    'warm_min8k': dict(warm_min=8192),
    'blend0.5': dict(blend=0.5),
    'blend0.2': dict(blend=0.2),
    'hyst1.5': dict(hyst=1.5),
    'margin1': dict(margin=1.0),
    'margin2': dict(margin=2.0),
    'decay0.995': dict(decay=0.995),
    'decay0.999': dict(decay=0.999),
    'budget8': dict(budget=8),
    'pending2': dict(pending=2, budget=64),
    'A:blend0.2+m1+d0.995': dict(blend=0.2, margin=1.0, decay=0.995),
    'B:min2k+blend0.2+m1+d0.995': dict(warm_min=2048, blend=0.2, margin=1.0, decay=0.995),
    'C:min2k+blend0.5+m2+d0.995': dict(warm_min=2048, blend=0.5, margin=2.0, decay=0.995),
    'D:min2k+blend0.2+m1+d0.995+b8': dict(warm_min=2048, blend=0.2, margin=1.0, decay=0.995, budget=8),
    'E:min2k+blend0.2+h1.5+d0.995': dict(warm_min=2048, blend=0.2, hyst=1.5, decay=0.995),
    'strata-rounds': dict(rounds=2, round_swaps=192, margin=1.5, decay=0.96),
}


def parse_policy(spec):
    """'name' of a preset, or k=v,k=v (keys of Policy)."""
    if spec in PRESETS:
        return Policy(spec, **PRESETS[spec])
    kw = {}
    for part in spec.split(','):
        k, v = part.split('=')
        kw[k] = (v.lower() in ('1', 'true', 'yes')) if k in ('no_promo', 'warm', 'fetch_adapt') else float(v)
        if k in ('warm_min', 'budget', 'pending', 'rounds', 'round_swaps'):
            kw[k] = int(float(v))
    return Policy(spec, **kw)


def print_table(rows, out=sys.stdout):
    out.write(f"{'policy':38s} {'hit%':>6s} {'promo/tok':>9s} {'PCIe MB/tok':>11s} {'RAM MB/tok':>10s} "
              f"{'warm MB/tok':>11s} {'warms':>5s}\n")
    for name, r in rows:
        out.write(f"{name:38s} {r['hit']:6.2f} {r['promo_tok']:9.2f} {r['pcie_mb_tok']:11.2f} "
                  f"{r['ram_mb_tok']:10.2f} {r['warm_mb_tok']:11.2f} {r['warms']:5d}\n")


# ------------------------------------------------------------------ self test

def write_trace(path, slots, blob, rows, ne=16, nu=2):
    """rows: (pos, win, phase, ids[L][nu], mask[L]) - the engine's writer layout (ling_prof.hpp)."""
    nl = len(slots)
    hb = 48 + 8 * nl
    hb += (-hb) % 8
    rb = 8 + nl * (2 * nu + 2)
    with open(path, 'wb') as f:
        f.write(b'LNGTRC01' + struct.pack('<8I', 1, hb, nl, 2, ne, nu, rb, 1) + b'\0' * 8)
        f.write(struct.pack(f'<{nl}i', *slots) + struct.pack(f'<{nl}I', *blob))
        f.write(b'\0' * (hb - 48 - 8 * nl))
        for pos, win, ph, ids, mask in rows:
            f.write(struct.pack('<IHBB', pos, win, ph, 2))
            for L in range(nl):
                f.write(struct.pack(f'<{nu}H', *ids[L]) + struct.pack('<H', mask[L]))


def selftest():
    import os
    import tempfile
    ok = True

    def check(c, msg):
        nonlocal ok
        if not c:
            ok = False
            print('FAIL', msg)

    # 1. warm rank: count desc, residents first on ties, scores min(8, 1.5 c / ref)
    pf = np.array([5, 0, 3, 3, 0, 1], np.int64)
    res = np.array([0, 1, 0, 1, 0, 0], bool)
    want, sc = warm_rank(pf, res, np.zeros(6), 3, 1.0)
    check(list(np.where(want)[0]) == [0, 2, 3], 'warm top-3')
    want, _ = warm_rank(np.array([5, 0, 0, 0, 0, 0]), np.array([0, 0, 0, 1, 1, 0], bool), np.zeros(6), 2, 1.0)
    check(list(np.where(want)[0]) == [0, 3], 'warm tie keeps a resident')
    check(abs(sc[0] - min(8.0, 1.5 * 5 / 3)) < 1e-9 and sc[1] == 0.0, 'warm scores')
    # blend 0: the decode scores alone decide, residents kept on ties
    want, sc0 = warm_rank(pf, res, np.array([0, 4, 0, 3, 0, 1.0]), 3, 0.0)
    check(list(np.where(want)[0]) == [1, 3, 5], 'blend 0 keeps decode ranking')
    # 2. trace roundtrip + replay: 2 layers, 16 experts, 2 used, 4 slots each
    slots, blob = [4, 4], [1000, 1000]
    rows = [(0, 0, 0, [[1, 2], [3, 4]], [0, 0]), (1, 0, 0, [[1, 2], [3, 4]], [0, 0])]
    for p in range(2, 12):
        rows.append((p, p, 1, [[1, 9], [3, 4]], [1, 3]))
    fd, path = tempfile.mkstemp(suffix='.trace')
    os.close(fd)
    try:
        write_trace(path, slots, blob, rows)
        s = read_trace(path, pf_tail=0)
        check(s.n_layers == 2 and s.n_expert == 16 and s.n_used == 2, 'header')
        check(sum(1 for e in s.events if e[0] == 'pf') == 1 and s.decode_tokens == 10, 'events')
        check(abs(100.0 * s.engine_hits / s.engine_picks - 75.0) < 1e-9, 'engine hit from mask')
        # static: profile ranks expert 0..3 -> layer0 sees 1 hit of 2 (expert 1), layer 1 sees 3 (yes) 4 (no)
        st = summarize(simulate(s, Policy('static', no_promo=True), None, fetch_layers=[]))
        check(abs(st['hit'] - 50.0) < 1e-9, f"static hit {st['hit']}")
        # today: the warm puts 1,2 / 3,4 in; expert 9 is promoted after its first miss (score 1 > victim 0)
        st = summarize(simulate(s, Policy('today'), None, fetch_layers=[]))
        check(st['promo_tok'] > 0 and st['hit'] > 90.0, f"today hit {st['hit']} promos {st['promo_tok']}")
        # hysteresis: a victim scoring 1.5 (warm) keeps its slot against a best of 1.0 .. until decayed
        st_h = summarize(simulate(s, Policy('h', margin=1e9), None, fetch_layers=[]))
        check(st_h['promo_tok'] == 0.0, 'an unreachable margin never promotes')
        # the promoted 9 scores 1.0 against a victim at 0: hyst alone (0 * g) still lets it in, margin 1 does not
        st_g = summarize(simulate(s, Policy('g', hyst=4.0), None, fetch_layers=[]))
        check(st_g['promo_tok'] > 0, 'hyst on a zero victim')
        st_m = summarize(simulate(s, Policy('m', margin=1.0), None, fetch_layers=[]))
        check(st_m['promo_tok'] == 0.0 or st_m['hit'] < st['hit'], 'margin 1 delays the promotion')
        # budget 0 = no promotion
        st_b = summarize(simulate(s, Policy('b', budget=0), None, fetch_layers=[]))
        check(st_b['promo_tok'] == 0.0, 'budget 0')
        # warm_min above the prompt size: no warm, placement stays 0..3
        st_w = summarize(simulate(s, Policy('w', warm_min=100, budget=0), None, fetch_layers=[]))
        check(st_w['warms'] == 0 and abs(st_w['hit'] - 50.0) < 1e-9, 'warm_min skips')
    finally:
        os.unlink(path)
    # 3. synthetic generator is deterministic for a seed
    prof = np.abs(np.random.default_rng(3).normal(size=(3, 32))) * 100
    a = synth(prof, [8, 8, 8], seed=5, n_req=2)
    b = synth(prof, [8, 8, 8], seed=5, n_req=2)
    check(len(a.events) == len(b.events) and all(
        (x[0] == y[0]) and np.array_equal(x[1], y[1]) for x, y in zip(a.events, b.events)), 'synth deterministic')
    print('selftest:', 'ALL PASSED' if ok else 'FAILED')
    return 0 if ok else 1


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trace')
    ap.add_argument('--synth', action='store_true')
    ap.add_argument('--profile', help='placement profile the run started from (LNGP); zero rows place 0..n-1')
    ap.add_argument('--truth-profile', help='synth: the routing distribution (default: --profile, zero rows '
                                            'filled from data/expert-profile-ling32.bin)')
    ap.add_argument('--slots', type=int, default=163, help='synth: VRAM slots per MoE layer (6520/40)')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--n-req', type=int, default=48)
    ap.add_argument('--sig-topic', type=float, default=0.9)
    ap.add_argument('--rho', type=float, default=0.7)
    ap.add_argument('--sig-doc', type=float, default=0.5)
    ap.add_argument('--sig-chunk', type=float, default=0.35)
    ap.add_argument('--sig-pstyle', type=float, default=0.6)
    ap.add_argument('--onepass', action='store_true', help='one prefill call (one warm) per request (part K)')
    ap.add_argument('--fetch-layers', default='8,9,10,11', help='blk numbers on the GPU-fetch path ("" = none)')
    ap.add_argument('--policies', default=','.join(PRESETS),
                    help='comma list of presets, or ";"-separated k=v specs')
    ap.add_argument('--validate', action='store_true', help='trace: today vs the engine bits (+-2 points)')
    ap.add_argument('--engine-policy', default='today',
                    help='validate: the policy the traced run used (today, static, or k=v spec)')
    ap.add_argument('--layers', action='store_true', help='per-layer hit rate of each policy')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    prof_place = load_profile(a.profile) if a.profile else None
    if a.trace:
        s = read_trace(a.trace, onepass=a.onepass)
    elif a.synth:
        if prof_place is None:
            raise SystemExit('--synth needs --profile')
        truth = load_profile(a.truth_profile) if a.truth_profile else prof_place.copy()
        if not a.truth_profile:
            try:
                gen = load_profile('data/expert-profile-ling32.bin')
                for L in range(min(len(truth), len(gen))):
                    if truth[L].sum() == 0:
                        truth[L] = gen[L]
            except OSError:
                pass
        n_trunk = TRUNK_LAYERS - TRUNK_DENSE
        truth = truth[:n_trunk]
        s = synth(truth, [a.slots] * n_trunk, seed=a.seed, n_req=a.n_req, sig_topic=a.sig_topic, rho=a.rho,
                  sig_doc=a.sig_doc, sig_chunk=a.sig_chunk, sig_pstyle=a.sig_pstyle, onepass=a.onepass)
    else:
        ap.error('--trace, --synth or --selftest')
    nd = getattr(s, 'dense_lead', TRUNK_DENSE)
    fetch = [int(x) - nd for x in a.fetch_layers.split(',') if x.strip()]
    specs = a.policies.split(';') if ';' in a.policies else a.policies.split(',')
    rows = []
    per_layer = []
    for sp in specs:
        pol = parse_policy(sp.strip())
        st = simulate(s, pol, prof_place, fetch_layers=fetch)
        rows.append((pol.name, summarize(st)))
        per_layer.append((pol.name, st['layer_hits'] / np.maximum(1, st['layer_picks']) * 100))
    print(f'decode tokens {s.decode_tokens}, prefill calls {sum(1 for e in s.events if e[0] == "pf")}, '
          f'layers {s.n_layers}, slots/layer {min(s.slots)}..{max(s.slots)}')
    print_table(rows)
    if a.layers:
        for name, h in per_layer:
            print(f'{name:38s} ' + ' '.join(f'{x:3.0f}' for x in h))
    if a.validate:
        if not a.trace or s.engine_picks == 0:
            raise SystemExit('--validate needs a trace with decode rows')
        # The GPU-fetch layers admit on the card; the trace's bits come from the host's slot table, which does not
        # follow those admissions (ling_trace.py shows them near 0 %), so they are left out on both sides.
        keep = [L for L in range(s.n_layers) if L not in set(fetch) and s.engine_layer_picks[L] > 0]
        st = simulate(s, parse_policy(a.engine_policy), prof_place, fetch_layers=fetch)
        eng = 100.0 * s.engine_layer_hits[keep].sum() / max(1, s.engine_layer_picks[keep].sum())
        sim = 100.0 * st['layer_hits'][keep].sum() / max(1, st['layer_picks'][keep].sum())
        good = abs(sim - eng) <= 2.0
        print(f'validate ({len(keep)} CPU-lane layers): engine {eng:.2f} % (trace bits), simulator '
              f'{a.engine_policy} {sim:.2f} % -> {"OK (+-2)" if good else "OFF by more than 2 points"}')
        worst = sorted(keep, key=lambda L: -abs(st['layer_hits'][L] / max(1, st['layer_picks'][L]) -
                                                s.engine_layer_hits[L] / s.engine_layer_picks[L]))[:5]
        print('  largest per-layer gaps (blk: engine/sim %): ' + ', '.join(
            f'{L + nd}: {100 * s.engine_layer_hits[L] / s.engine_layer_picks[L]:.0f}/'
            f'{100 * st["layer_hits"][L] / max(1, st["layer_picks"][L]):.0f}' for L in worst))
        return 0 if good else 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
