"""ADR quantile pass rule, unit tests (no simulator, 2026-12-09): mdp/adr_state.py (fit_line, QuantileRef, AdrState with rule="quantile"),
robots/h1_2/adr_ranges.py (rule_settings, the 90 % guard) and the glue mdp/adr.py (adr_count, adr_gate) on a stub env, the REAL files
loaded as scripts/test_adr.py loads them. Checks:
  1. the maths on synthetic data with known answers: the least-squares line q ~ a f + b (1 - f) recovered exactly; residuals built
     orthogonal to the design, so r05 = their 5th percentile by linear interpolation, computed independently; the degenerate cases
     (every f_s = 0, every f_s = 1, var(f_s) just below / above REF_VAR_MIN) fall back to a = b = mean q;
  2. the ring: not ready until ref_n episodes, oldest dropped, a batch larger than the ring keeps its newest, entries oldest first;
  3. the rule on AdrState's real end_episodes path: no score before the ring is full (edges skipped, no decision); nominal pass ~
     (1 - q_pct) x time-out rate; edges drawn like nominal pass alike and WIDEN, edges tracking 0.10 worse fail and SHRINK; a fall fails
     whatever q; an episode is scored before its own batch enters the ring; very few non-fallen episodes = a slow ring, nothing scored;
     a kernel change clears the ring and unscores running episodes; the step-count check; the log keys;
  4. the checkpoint: the ring through torch.save / torch.load(weights_only=True); its kernel checked at the first gate (another kernel
     drops it); a rho-rule state (no ring) and None -> an empty ring; a smaller ref_n keeps the newest; the rho rule ignores a ring;
  5. the settings: rule_settings ({} for the default = env.yaml unchanged), its refusals, t_hi < 0.9 refused;
  6. the glue on a stub env: adr_count = |cmd| < the reward term's cmd_thr per step, adr_gate passes the lengths and sees a ladder step;
  7. (scripts/adr/data/, or --rows) the MEASURED episodes of sr1_stick_hist_adr @196946 (scripts/adr/measure_gate.py, 1024 envs x 15000
     steps, sampled actions): the batch fit reproduces the offline numbers (a 0.922, b 0.207, r05 -0.072; nominal 0.944 in-sample,
     edges lo 0.958 / hi 0.933), and the episodes streamed through end_episodes in their recorded order (ring 2048, every episode scored
     before it enters) give the offline crossfit numbers (non-edge 0.939, edge 0.958 / 0.931) within 3 standard errors.
Usage: python -I scripts/test_adr_quantile.py [--rows <rows.csv>]   (any python with torch; section 7 needs numpy and the rows file)
"""
import argparse
import importlib.util
import math
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
# the measured episodes (2026-12-09): scripts/adr/measure_gate.py on milestone sr1_stick_hist_adr_2026-12-08/model_196946.pt (md5 e1d72caa),
# --actions sample --num_envs 1024 --steps 15000 --seed 1, end-of-training levels; its rows.csv (md5 97a2ebe4) cut to the nine columns the
# rule reads, gzip (65 kB). A full rows.csv of another measurement can be given with --rows.
ROWS = str(REPO / "scripts/adr/data/gate_rows_sr1_stick_hist_adr_196946.csv.gz")
FAILS = []


def check(c, msg):
    print(("  ok  " if c else "  FAIL ") + msg)
    if not c:
        FAILS.append(msg)


def refused(fn, *a, **kw) -> bool:
    try:
        fn(*a, **kw)
    except AssertionError:
        return True
    return False


def load():
    """the real files, as scripts/test_adr.py loads them (adr.py inside a stub package)"""
    spec = importlib.util.spec_from_file_location("test_adr", REPO / "scripts/test_adr.py")
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)
    return T.load()


def pct_linear(xs, p):
    """the p-quantile with linear interpolation (numpy's default), pure python: an independent check of torch.quantile"""
    s = sorted(xs)
    h = (len(s) - 1) * p
    lo = int(math.floor(h))
    return s[lo] + (h - lo) * (s[min(lo + 1, len(s) - 1)] - s[lo])


def synthetic(n, a=0.92, b=0.21, spread=0.05, seed=0):
    """n episodes (n even): f_s on a grid in [0, 0.9], residual +e / -e at the SAME f_s (orthogonal to the design: the fit recovers a, b
    exactly and the residuals are the e's), e from a fixed grid of n / 2 values in (0, spread]"""
    g = torch.Generator().manual_seed(seed)
    half = n // 2
    f = (torch.arange(half, dtype=torch.float64) % 10) / 10.0
    e = spread * (torch.arange(1, half + 1, dtype=torch.float64) / half)[torch.randperm(half, generator=g)]
    f2 = torch.cat([f, f])
    e2 = torch.cat([e, -e])
    return a * f2 + b * (1 - f2) + e2, f2, e2


# ── 1. the maths ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_maths(AS):
    print("1. the maths (fit_line, the residual quantile)")
    q, f, e = synthetic(2048)
    a, b, line = AS.fit_line(q, f)
    check(line and abs(a - 0.92) < 1e-12 and abs(b - 0.21) < 1e-12, f"exact line recovered: a {a:.12f} (0.92), b {b:.12f} (0.21)")
    r = AS.QuantileRef(2048, 0.05)
    r.add(q, f)
    want = pct_linear(e.tolist(), 0.05)
    check(r.ready and abs(r.r05 - want) < 1e-12 and abs(r.a - 0.92) < 1e-12,
          f"r05 = the 5th percentile of the residuals by linear interpolation: {r.r05:.6f} = pure-python {want:.6f} (residual grid +-0.05)")
    check(abs(float((r.residual(q, f) >= r.r05).double().mean()) - 0.95) < 1e-3,
          f"in-sample share at or above r05: {float((r.residual(q, f) >= r.r05).double().mean()):.4f} (0.95 by construction)")
    # worked number of the module doc: a 0.922, b 0.207, r05 -0.072 at f_s 0.30 -> q >= 0.349
    thr = 0.30 * 0.922 + 0.70 * 0.207 - 0.072
    check(abs(thr - 0.3495) < 1e-9, f"worked threshold: f_s 0.30 -> q >= 0.30 x 0.922 + 0.70 x 0.207 - 0.072 = {thr:.4f}")
    for name, ff in (("every f_s = 0", torch.zeros(512, dtype=torch.float64)), ("every f_s = 1", torch.ones(512, dtype=torch.float64))):
        qq = 0.3 + 0.01 * torch.randn(512, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
        a, b, line = AS.fit_line(qq, ff)
        check(not line and a == b and abs(a - float(qq.mean())) < 1e-12, f"{name}: singular design -> the mean model a = b = mean q {a:.4f}")
    base = torch.tensor([0.0, 1.0] * 256, dtype=torch.float64)
    for sd, want_line in ((0.0315, False), (0.0320, True)):           # var = sd^2: 0.000992 < 1e-3 <= 0.001024
        ff = 0.5 + sd * (2 * base - 1)
        qq = 0.2 + 0.7 * ff
        a, b, line = AS.fit_line(qq, ff)
        ok = (line == want_line) and (abs(a - 0.9) < 1e-9 and abs(b - 0.2) < 1e-9 if line else abs(a - b) < 1e-15)
        check(ok, f"f_s sd {sd} (var {sd * sd:.6f} vs REF_VAR_MIN {AS.REF_VAR_MIN}): {'line a 0.9 b 0.2' if want_line else 'mean model'}")


# ── 2. the ring ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_ring(AS):
    print("2. the ring (QuantileRef)")
    r = AS.QuantileRef(8, 0.05)
    r.add(torch.arange(5, dtype=torch.float64), torch.zeros(5, dtype=torch.float64))
    check(not r.ready and r.count == 5 and r.a is None and r.r05 is None, "5 of 8: not ready, no fit (a, r05 None)")
    r.add(torch.arange(5, 12, dtype=torch.float64), torch.zeros(7, dtype=torch.float64))
    q, _ = r.entries()
    check(r.ready and q.tolist() == [4.0, 5, 6, 7, 8, 9, 10, 11] and r.pos == 4, f"12 added to a ring of 8: the newest 8 kept, oldest first {q.tolist()}")
    r.add(torch.arange(100, 120, dtype=torch.float64), torch.zeros(20, dtype=torch.float64))
    q, _ = r.entries()
    check(q.tolist() == [float(x) for x in range(112, 120)], "a batch of 20 into a ring of 8: its newest 8, oldest first")
    r.clear()
    check(r.count == 0 and not r.ready and r.a is None, "clear(): empty, no fit")


# ── 3. the rule on AdrState ────────────────────────────────────────────────────────────────────────────────────────────────────────
def make(AS, RA, n_env, **kw):
    s = dict(n_buffer=256, rule="quantile", q_pct=0.05, ref_n=2048, nominal_window=1024)
    s.update(kw)
    return AS.AdrState(("stick",), RA.table(("stick",)), n_env, "cpu", **s)


def episodes(st, ids, kind, f, L=3000):
    """begin episodes on ids (kind -1 nominal, 0 / 1 stick lo / hi) with standing share f, counted step by step as adr_count does"""
    n = len(ids)
    k = torch.full((n,), -1 if kind < 0 else 0, dtype=torch.long)
    side = torch.full((n,), max(kind, 0), dtype=torch.long)
    st.begin_episodes(ids, k, side, torch.ones(n, dtype=torch.bool))
    st.env_stand[ids] = torch.round(f * L).float()
    st.env_steps[ids] = float(L)


def test_rule(AS, RA):
    print("3. the rule on AdrState.end_episodes (rule quantile)")
    g = torch.Generator().manual_seed(7)
    N = 4096
    ids = torch.arange(N)
    st = make(AS, RA, N)
    L = torch.full((N,), 3000.0)

    def batch(kind, shift=0.0, to_rate=1.0):
        f = torch.rand(N, generator=g, dtype=torch.float64) * 0.9
        q = 0.92 * f + 0.21 * (1 - f) + 0.045 * torch.randn(N, generator=g, dtype=torch.float64) + shift
        to = torch.rand(N, generator=g) < to_rate
        episodes(st, ids, kind, f)
        fq = st.env_stand[ids].double() / 3000.0                      # the f_s the state will compute (rounded to whole steps)
        return q.float(), to, fq

    q, to, _ = batch(0)                                               # 4096 edge episodes BEFORE any reference
    d = st.end_episodes(ids, to, q, L)
    check(not d and st.skipped == N and sum(st.buf_n) == 0 and st.nominal_pass is None,
          f"no reference yet: {st.skipped} edge episodes skipped (not scored), no decision, nominal_pass None")
    q, to, _ = batch(-1)
    st.end_episodes(ids[:2047], to[:2047], q[:2047], L[:2047])
    check(not st.ref.ready and st.ref.count == 2047, "2047 nominal time-outs: the ring of 2048 still not full -> still no reference")
    st.end_episodes(ids[2047:2048], to[2047:2048], q[2047:2048], L[2047:2048])
    check(st.ref.ready and st.nominal_pass is None, "the 2048th fills it: reference a {:.3f} b {:.3f} r05 {:+.4f}; the episode that "
          "filled it was not scored against itself (nominal_pass still None)".format(st.ref.a, st.ref.b, st.ref.r05))
    q, to, _ = batch(-1, to_rate=0.994)
    st.end_episodes(ids, to, q, L)
    p_nom = st.score_s[-1] / st.score_n[-1]
    se = math.sqrt(0.944 * 0.056 / N)
    check(abs(p_nom - 0.95 * 0.994) < 4 * se + 0.01, f"nominal pass {p_nom:.4f} ~ (1 - q_pct) x time-out 0.95 x 0.994 = 0.944 (4 SE {4 * se:.4f} "
                                                      "+ the ring's own error)")
    w0 = st.w["stick"]
    q, to, _ = batch(0, to_rate=0.994)                               # edges drawn like nominal: lo side, 4096 episodes = 16 buffers
    d = st.end_episodes(ids, to, q, L)
    p_e = st.score_s[0] / st.score_n[0]
    check(len(d) == 16 and st.n_widen["stick"] >= 14 and st.w["stick"] > w0 and abs(p_e - p_nom) < 0.02,
          f"edges drawn LIKE the nominal: pass {p_e:.4f} (nominal {p_nom:.4f}); 16 decisions, {st.n_widen['stick']} WIDEN -> w {st.w['stick']:g}")
    q, to, _ = batch(1, shift=-0.10, to_rate=0.994)                  # edges tracking 0.10 worse: hi side
    w1 = st.w["stick"]
    d = st.end_episodes(ids, to, q, L)
    p_bad = st.score_s[1] / st.score_n[1]
    want = 0.5 * math.erfc(((0.10 - 1.645 * 0.045) / 0.045) / math.sqrt(2))   # pass needs e >= 0.10 + r05, r05 ~ -1.645 sd
    check(abs(p_bad - 0.994 * want) < 0.03 and st.n_shrink["stick"] == 16 and st.w["stick"] < w1,
          f"edges tracking 0.10 WORSE: pass {p_bad:.3f} (P(z >= (0.10 - 1.645 x 0.045) / 0.045 = 0.58) x 0.994 = {0.994 * want:.3f}), "
          f"every buffer <= 0.6 -> 16 SHRINK -> w {st.w['stick']:g}")
    q, to, _ = batch(0, shift=+0.2, to_rate=0.0)
    n0, s0 = st.score_n[0], st.score_s[0]
    st.end_episodes(ids, to, q, L)
    check(st.score_n[0] - n0 == N and st.score_s[0] == s0, "a fall fails whatever q: 4096 edge falls tracking 0.2 ABOVE the line, 0 pass")
    # the episode is scored BEFORE its batch enters the ring
    st2 = make(AS, RA, 4, ref_n=256)
    st2.ref.add(torch.full((256,), 0.5, dtype=torch.float64) + 0.01 * torch.randn(256, generator=g, dtype=torch.float64),
                torch.rand(256, generator=g, dtype=torch.float64))
    r05 = st2.ref.r05
    episodes(st2, torch.arange(4), -1, torch.full((4,), 0.5, dtype=torch.float64))
    st2.end_episodes(torch.arange(4), torch.ones(4, dtype=torch.bool), torch.full((4,), 0.2), torch.full((4,), 3000.0))
    check(st2.score_n[-1] == 4 and st2.score_s[-1] == 0 and st2.ref.r05 != r05,
          "scored before entering: 4 nominal episodes at q 0.2 under a reference at 0.5 FAIL (0 of 4), and only then enter the ring")
    # very few non-fallen episodes: the ring takes time-outs only
    st3 = make(AS, RA, N, ref_n=2048)
    for _ in range(3):
        q, to, _ = batch(-1, to_rate=0.10)
        episodes(st3, ids, -1, torch.rand(N, generator=g, dtype=torch.float64))
        st3.end_episodes(ids, to, q, L)
    check(not st3.ref.ready and 1000 < st3.ref.count < 1500 and st3.nominal_pass is None,
          f"90 % falls: 3 x 4096 nominal episodes put only {st3.ref.count} time-outs in the ring (< 2048): no reference, nothing scored")
    # every f_s = 0 (a moving-only command mix): the mean model still scores
    st4 = make(AS, RA, N, ref_n=2048)
    episodes(st4, ids, -1, torch.zeros(N, dtype=torch.float64))
    st4.end_episodes(ids, torch.ones(N, dtype=torch.bool), (0.2 + 0.03 * torch.randn(N, generator=g)).float(), L)
    episodes(st4, ids, 0, torch.zeros(N, dtype=torch.float64))
    st4.end_episodes(ids, torch.ones(N, dtype=torch.bool), (0.2 + 0.03 * torch.randn(N, generator=g)).float(), L)
    p4 = st4.score_s[0] / st4.score_n[0]
    check(st4.ref.line is False and abs(p4 - 0.95) < 0.02, f"every f_s 0: the mean model (ref_line 0), edges alike pass {p4:.3f} (0.95)")
    # a kernel change
    st5 = make(AS, RA, N, ref_n=256)
    check(not st5.check_kernel([["std", 0.15]]) and st5.kernel == [["std", 0.15]], "first sight of the kernel: recorded, not a change")
    episodes(st5, ids, -1, torch.rand(N, generator=g, dtype=torch.float64))
    st5.end_episodes(ids[:300], torch.ones(300, dtype=torch.bool), torch.rand(300, generator=g), L[:300])
    episodes(st5, ids, 0, torch.rand(N, generator=g, dtype=torch.float64))
    changed = st5.check_kernel([["std", 0.0817]])
    check(changed and st5.ref.count == 0 and not bool(st5.env_valid.any()) and st5.kernel_changes == 1,
          "the ladder steps (std 0.15 -> 0.0817): ring cleared (300 -> 0), every running episode unscored, kernel_changes 1")
    sk = st5.skipped
    st5.end_episodes(ids, torch.ones(N, dtype=torch.bool), torch.rand(N, generator=g), L)
    check(st5.skipped == sk and st5.ref.count == 0 and sum(st5.buf_n) == 0, "the straddling episodes then end: not scored, not in the ring")
    # the step-count check
    st6 = make(AS, RA, 4, ref_n=256)
    episodes(st6, torch.arange(4), -1, torch.full((4,), 0.5, dtype=torch.float64))
    st6.end_episodes(torch.arange(4), torch.ones(4, dtype=torch.bool), torch.full((4,), 0.5), torch.tensor([3000.0, 3000.0, 2999.0, 3001.0]))
    check(st6.count_mismatch == 2, "step count vs episode length: 2 of 4 episodes off by one step counted as mismatches")
    log = st.log_dict()
    want = 5 * 1 + 2 + 2 * 1 + 7
    check(len(log) == want and all(math.isfinite(v) for v in log.values()) and log["ref_fill"] == 1.0
          and abs(log["ref_r05"] - st.ref.r05) < 1e-12 and log["stick_lo_pass"] < 0.01 and abs(log["stick_hi_pass"] - p_bad) < 0.1,
          f"log dict: {len(log)} keys (5 per group + 2 of the rho rule, + 2 per group edge pass + ref_fill / a / b / r05 / line / "
          f"kernel_changes / skipped), finite; the lo-side pass after 4096 falls < 0.01, the hi side ~ {p_bad:.3f}: "
          + ", ".join(f"{k} {v:.3f}" for k, v in log.items() if k.startswith(("ref_", "stick_lo_p", "stick_hi_p", "nominal_p"))))
    st7 = AS.AdrState(("stick",), RA.table(("stick",)), 4, "cpu")
    check(st7.rule == "rho" and not hasattr(st7, "ref") and len(st7.log_dict()) == 7 and "rule" not in st7.settings(),
          "the default rule: no ring, no counters, the log dict and the settings exactly as before (7 keys for one group)")


# ── 4. the checkpoint ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_checkpoint(AS, RA, tmp):
    print("4. the checkpoint")
    g = torch.Generator().manual_seed(3)
    st = make(AS, RA, 8, ref_n=512)
    q, f, _ = synthetic(600)
    st.ref.add(q, f)
    st.kernel = [["cmd_thr", 0.03], ["std", 0.0817], ["std_stand", 0.5]]
    st.edge_pass = [0.93, None]
    st.w["stick"] = 0.15
    sd = st.state_dict()
    torch.save({"infos": {"adr": sd}}, f"{tmp}/ck.pt")
    back = torch.load(f"{tmp}/ck.pt", weights_only=True)["infos"]["adr"]
    st2 = make(AS, RA, 8, ref_n=512)
    msg = st2.load_state_dict(back)
    q1, f1 = st.ref.entries()
    q2, f2 = st2.ref.entries()
    check(torch.equal(q1, q2) and torch.equal(f1, f2) and st2.ref.a == st.ref.a and st2.ref.r05 == st.ref.r05 and st2.kernel == st.kernel
          and st2.edge_pass == [0.93, None] and st2.w["stick"] == 0.15 and "restored" in msg,
          f"round trip (torch.load weights_only=True): the ring bit for bit (512, oldest first), a / r05 refitted equal, kernel, edge pass, w "
          f"[{msg[msg.index('quantile'):][:60]}...]")
    check(not st2.check_kernel(st.kernel) and st2.ref.ready, "a resume at the SAME kernel: the restored ring kept at the first gate call")
    st3 = make(AS, RA, 8, ref_n=512)
    st3.load_state_dict(back)
    check(st3.check_kernel([["cmd_thr", 0.03], ["std", 0.15], ["std_stand", 0.5]]) and st3.ref.count == 0,
          "a warm start whose ladder restarted (std 0.15 vs the saved 0.0817): the restored ring DROPPED at the first gate call")
    st4 = make(AS, RA, 8, ref_n=256)
    st4.load_state_dict(back)
    q4, _ = st4.ref.entries()
    check(st4.ref.count == 256 and torch.equal(q4, q1[-256:]), "ref_n 512 -> 256: the newest 256 of the saved ring kept")
    rho = AS.AdrState(("stick",), RA.table(("stick",)), 8, "cpu")
    rho.w["stick"] = 0.2
    for _ in range(166):                                              # sr1_stick_hist_adr's last log: stick_lo_fill 0.647 = 166 of 256
        rho.record(0, 0)
    st5 = make(AS, RA, 8)
    m5 = st5.load_state_dict(rho.state_dict())
    check("ref" not in rho.state_dict() and st5.ref.count == 0 and st5.w["stick"] == 0.2 and "no reference" in m5,
          "a rho-rule checkpoint (sr1_stick_hist_adr's kind, no 'ref'): widths restored, an EMPTY ring")
    rho2 = AS.AdrState(("stick",), RA.table(("stick",)), 8, "cpu")
    rho2.load_state_dict(rho.state_dict())
    check(sum(st5.buf_n) == 0 and "the pass rule changed" in m5 and rho2.buf_n[0] == 166,
          "its 166 edge episodes scored under the RHO rule are not carried into the quantile rule's buffer (cleared); rho -> rho keeps them")
    st6 = make(AS, RA, 8)
    st6.ref.add(q, f)
    m6 = st6.load_state_dict(None)
    check(st6.ref.count == 0 and st6.w["stick"] == 0.0 and "no reference" in m6, "no ADR state at all (a non-ADR parent): adr_init, empty ring")
    rho2 = AS.AdrState(("stick",), RA.table(("stick",)), 8, "cpu")
    rho2.load_state_dict(back)
    check(rho2.w["stick"] == 0.15 and not hasattr(rho2, "ref"), "a quantile checkpoint into a rho-rule run: widths restored, the ring ignored")


# ── 5. the settings ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_settings(RA):
    print("5. the settings (adr_ranges)")
    check(RA.rule_settings() == {} and RA.rule_settings("rho", 0.05, 2048) == {},
          "the default rule writes NOTHING into events.adr.params.settings (env.yaml of every earlier row unchanged)")
    check(RA.rule_settings("quantile") == {"rule": "quantile", "q_pct": 0.05, "ref_n": 2048}, "quantile: rule / q_pct 0.05 / ref_n 2048")
    rej = [refused(RA.rule_settings, "bogus"), refused(RA.rule_settings, "rho", 0.06), refused(RA.rule_settings, "rho", 0.05, 4096),
           refused(RA.rule_settings, "quantile", 0.04), refused(RA.rule_settings, "quantile", 0.10), refused(RA.rule_settings, "quantile", 0.05, 128)]
    check(all(rej), f"refused ({sum(rej)}/{len(rej)}): an unknown rule; q_pct / ref_n moved with the rho rule; q_pct 0.04 (looser than "
                    "5 %: a back door around the 90 % gate) and 0.10 (the nominal itself below 0.9); ref_n 128")
    cs = RA.check_settings
    check(refused(cs, ("stick",), None, {}, None, False, t_hi=0.85, t_lo=0.6) and cs(("stick",), None, {}, None, False, t_hi=0.9)[0] == ("stick",)
          and cs(("stick",), None, {}, None, False, t_hi=1.0, t_lo=0.99)[0] == ("stick",),
          "t_hi 0.85 refused (the 90 % gate, 2026-12-07); 0.9 and 1.0 accepted")


# ── 6. the glue ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_glue(AS, RA, A):
    print("6. the glue (mdp/adr.py) on a stub env")
    n = 4
    s = dict(RA.SETTINGS)
    s.update(RA.rule_settings("quantile", 0.05, 256))
    params = {"groups": ["stick"], "table": RA.table(("stick",)), "init": {}, "settings": s, "track_term": "track_lin_vel_xy",
              "static_ratio": 1.0, "restore": True, "asset_cfg": SimpleNamespace(name="robot")}
    tp = {"std": 0.15, "std_stand": 0.5, "command_name": "base_velocity", "cmd_thr": 0.03, "cref": 0.1099, "fmin": 0.25}
    cmd = torch.zeros(n, 3)
    sums = torch.zeros(n)
    env = SimpleNamespace(num_envs=n, device="cpu", step_dt=0.02, common_step_counter=0, episode_length_buf=torch.zeros(n, dtype=torch.long),
                          event_manager=SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(params=params)),
                          reward_manager=SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(weight=8.3361, params=tp),
                                                         _episode_sums={"track_lin_vel_xy": sums}),
                          command_manager=SimpleNamespace(get_command=lambda name: cmd),
                          termination_manager=SimpleNamespace(time_outs=torch.ones(n, dtype=torch.bool)))
    a = A.get_adr(env)
    check(a.rule == "quantile" and a.ref.n == 256, "get_adr: the rule settings from events.adr.params.settings -> AdrState(rule quantile, ref_n 256)")
    a.begin_episodes(torch.arange(n), torch.full((n,), -1), torch.zeros(n, dtype=torch.long), torch.ones(n, dtype=torch.bool))
    seq = [(0.0, 0.0, 0.0), (0.02, 0.0, 0.0), (0.0, 0.0, 0.029), (0.03, 0.0, 0.0), (0.5, 0.0, 0.0)]   # |cmd| 0, .02, .029, .03, .5
    for c in seq:
        cmd[:] = torch.tensor(c)
        A.adr_count(env, None)
    check(a.env_stand.tolist() == [3.0] * n and a.env_steps.tolist() == [5.0] * n,
          "adr_count: 5 steps at |cmd| 0, 0.02, 0.029, 0.03, 0.5 -> 3 standing (strictly below cmd_thr 0.03, the reward's own gate)")
    A.adr_gate(env, None)
    check(a.kernel == [["cmd_thr", 0.03], ["cref", 0.1099], ["fmin", 0.25], ["std", 0.15], ["std_stand", 0.5]],
          f"the kernel key = the tracking term's numeric params, sorted (the weight and the command name left out): {a.kernel}")
    a.ref.add(torch.rand(256, dtype=torch.float64), torch.rand(256, dtype=torch.float64))
    tp["std"] = 0.10                                                     # the ladder steps
    A.adr_gate(env, None)
    check(a.kernel_changes == 1 and a.ref.count == 0 and not bool(a.env_valid.any()), "adr_gate sees the ladder step 0.15 -> 0.10: ring cleared")
    a.begin_episodes(torch.arange(n), torch.full((n,), -1), torch.zeros(n, dtype=torch.long), torch.ones(n, dtype=torch.bool))
    for _ in range(5):
        A.adr_count(env, None)
    env.episode_length_buf[:] = torch.tensor([5, 5, 4, 5])
    sums[:] = 0.6 * 8.3361 * 0.02 * env.episode_length_buf.float()
    seen = {}
    real = a.end_episodes
    a.end_episodes = lambda ids, to, q, length=None: (seen.update(q=q.clone(), L=None if length is None else length.clone()), real(ids, to, q, length))[1]
    log = A.adr_gate(env, torch.arange(n))
    check(torch.allclose(seen["q"], torch.full((n,), 0.6)) and seen["L"].tolist() == [5.0, 5.0, 4.0, 5.0] and a.count_mismatch == 1
          and a.ref.count == 4 and len(log) == 16,
          f"adr_gate (quantile): q 0.6, the lengths passed; env 2's length 4 vs 5 counted steps = 1 mismatch; 4 into the ring; {len(log)} log keys")


# ── 7. the measured episodes ───────────────────────────────────────────────────────────────────────────────────────────────────────
def test_measured(AS, RA, path):
    print(f"7. the measured episodes ({path})")
    try:
        import numpy as np
    except ImportError:
        print("  SKIP numpy not importable here")
        return
    if not os.path.isfile(path):
        print("  SKIP the rows file is not here (regenerate: scripts/adr/measure_gate.py, its docstring)")
        return
    import gzip
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as fh:
        R0 = np.genfromtxt(fh, delimiter=",", names=True)
    R = R0[R0["valid"] > 0.5]
    to, nom = R["timed_out"] > 0.5, R["group"] < -0.5
    lo, hi = (R["group"] == 0) & (R["side"] == 0), (R["group"] == 0) & (R["side"] == 1)
    t = lambda x: torch.tensor(x, dtype=torch.float64)
    # (a) batch: the whole measured nominal set as the reference (in-sample), the offline analysis
    ref = AS.QuantileRef(int((nom & to).sum()), 0.05)
    ref.add(t(R["q"][nom & to]), t(R["f_stand"][nom & to]))
    perf = (t(to.astype(float)) > 0.5) & (ref.residual(t(R["q"]), t(R["f_stand"])) >= ref.r05)
    pn, pl, ph = (float(perf[t(m.astype(float)) > 0.5].double().mean()) for m in (nom, lo, hi))
    check(abs(ref.a - 0.9219) < 5e-4 and abs(ref.b - 0.2073) < 5e-4 and abs(ref.r05 + 0.0719) < 5e-4 and abs(pn - 0.944) < 1e-3
          and abs(pl - 0.958) < 1e-3 and abs(ph - 0.933) < 1e-3,
          f"batch fit over the {ref.n} measured nominal time-outs: a {ref.a:.4f} b {ref.b:.4f} r05 {ref.r05:+.4f}; pass nominal {pn:.3f} "
          f"(in-sample), stick lo {pl:.3f}, hi {ph:.3f} (offline 0.922 / 0.207 / -0.072; 0.944, 0.958 / 0.933)")
    # (b) streamed through the real end_episodes in the recorded order: ring 2048, each episode scored before it enters
    order = np.argsort(R["step"], kind="stable")
    R = R[order]
    n_env = int(R0["env"].max()) + 1
    st = AS.AdrState(("stick",), RA.table(("stick",)), n_env, "cpu", n_buffer=1 << 40, rule="quantile", q_pct=0.05, ref_n=2048)
    for s in np.unique(R["step"]):
        B = R[R["step"] == s]
        ids = torch.as_tensor(B["env"].astype(np.int64))
        k = torch.as_tensor(np.where(B["group"] < -0.5, -1, B["group"]).astype(np.int64))
        st.begin_episodes(ids, k, torch.as_tensor(B["side"].astype(np.int64)), torch.ones(len(B), dtype=torch.bool))
        L = torch.as_tensor(B["ep_len"], dtype=torch.float32)
        st.env_steps[ids] = L
        st.env_stand[ids] = torch.as_tensor(B["f_stand"], dtype=torch.float32) * L
        st.end_episodes(ids, torch.as_tensor(B["timed_out"] > 0.5), torch.as_tensor(B["q"], dtype=torch.float32), L)
    rates = {}
    for name, c, off in (("nominal", -1, 0.939), ("stick lo", 0, 0.958), ("stick hi", 1, 0.931)):
        n, p = st.score_n[c], st.score_s[c] / max(st.score_n[c], 1)
        se = math.sqrt(p * (1 - p) / max(n, 1))
        rates[name] = (p, se, n, off)
    ok = all(abs(p - off) <= 3 * se for p, se, n, off in rates.values()) and st.count_mismatch == 0
    check(ok, "streamed (ring 2048, out-of-sample): " + "; ".join(f"{k} {p:.3f} +- {se:.3f} (n {n}; offline {off})" for k, (p, se, n, off)
                                                                     in rates.items()) + f"; first {st.skipped} edge episodes skipped while the ring filled")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=ROWS)
    args = ap.parse_args()
    torch.set_default_dtype(torch.float32)
    RA, AS, A = load()
    test_maths(AS)
    test_ring(AS)
    test_rule(AS, RA)
    with tempfile.TemporaryDirectory(prefix="test_adr_q_") as tmp:
        test_checkpoint(AS, RA, tmp)
    test_settings(RA)
    test_glue(AS, RA, A)
    test_measured(AS, RA, args.rows)
    print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAIL(S):\n  " + "\n  ".join(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
