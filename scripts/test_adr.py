"""ADR unit tests (no simulator, 2026-12-07): robots/h1_2/adr_ranges.py, mdp/adr_state.py and the env glue mdp/adr.py, the REAL files
(adr.py with stubbed isaaclab / s8 / stick imports and a stub env). Checks:
  1. the ranges at w = 0 / 0.5 / 1 for every group, one worked number each (stick left ankle pitch, gain knee + hip, delay in ms, com x /
     mass, misc armature / IMU pitch); nesting lo1 <= lo0 <= hi0 <= hi1 everywhere; pair_mean symmetric; an override; refusals of the
     table; AdrState.bounds (float32) = adr_ranges.bounds; the gene's settings refusals (adr_ranges.check_settings).
  2. the draws: p_boundary over 1e5 resets (+ the group and side shares), boundary values EXACTLY on the bound (torch.equal), the other
     groups of a boundary env and every group of a non-boundary env inside [lo, hi], two joints drawn independently.
  3. the state machine: widen / shrink / hold, the clamp at w_min / w_max, 20 widenings land on 1.0 exactly, exactly n_buffer episodes
     per decision, buffers independent per group and side, no freeze when one side never fills, time-out required, invalid (initial)
     episodes not scored, skipped before q_nom exists, the nominal running mean (worked number), the relative gate with a nominal that
     DRIFTS down (no freeze; an absolute gate would freeze) and up (no flood; an absolute gate would flood), nominal_pass.
  4. the checkpoint: state_dict -> torch.save -> torch.load(weights_only=True) -> load_state_dict round trip; a state-less parent (None,
     {}, infos without "adr") -> adr_init; a partial state; n_buffer changed -> buffers cleared; a version mismatch refused; the REAL
     rsl_rl OnPolicyRunner.save / load carrying it in `infos` through mdp.adr.attach_to_runner (resumed and scratch).
  5. the glue on a stub env: adr_gate's q = episode_sum / (weight x step_dt x length) (worked number), adr_reset's validity from the
     episode length (the initial reset is not scored), only the resetting envs drawn, the fill-rate formula at the training scale.
Usage: python -I scripts/test_adr.py   (any python with torch; section 4's rsl_rl part needs rsl_rl, else it is reported skipped)
"""
import importlib.util
import math
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion"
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
    spec = importlib.util.spec_from_file_location("adr_ranges", PKG / "robots/h1_2/adr_ranges.py")
    RA = importlib.util.module_from_spec(spec); spec.loader.exec_module(RA)
    spec = importlib.util.spec_from_file_location("adrpkg.adr_state", PKG / "mdp/adr_state.py")
    AS = importlib.util.module_from_spec(spec); spec.loader.exec_module(AS)
    # mdp/adr.py inside a stub package: isaaclab.managers, s8 and stick stubbed (the writes are replaced in the tests)
    m = {n: types.ModuleType(n) for n in ("isaaclab", "isaaclab.managers")}
    m["isaaclab.managers"].SceneEntityCfg = lambda name, **kw: SimpleNamespace(name=name, **kw)
    sys.modules.update(m)
    pk = types.ModuleType("adrpkg"); pk.__path__ = []
    s8 = types.ModuleType("adrpkg.s8"); st = types.ModuleType("adrpkg.stick")
    pk.s8, pk.stick, pk.adr_state = s8, st, AS
    sys.modules.update({"adrpkg": pk, "adrpkg.s8": s8, "adrpkg.stick": st, "adrpkg.adr_state": AS})
    spec = importlib.util.spec_from_file_location("adrpkg.adr", PKG / "mdp/adr.py")
    A = importlib.util.module_from_spec(spec); sys.modules["adrpkg.adr"] = A; spec.loader.exec_module(A)
    return RA, AS, A


def close(a, b, tol=1e-6):
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


# ── 1. ranges ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_ranges(RA, AS):
    print("1. the ranges")
    t = RA.table()
    b = lambda g, p, w: RA.bounds(t[g][p], w)
    check(close(b("stick", "left_ankle_pitch_joint", 0), (1.071, 1.309)) and close(b("stick", "left_ankle_pitch_joint", 0.5), (0.833, 1.547))
          and close(b("stick", "left_ankle_pitch_joint", 1), (0.595, 1.785)),
          "stick left ankle pitch (measured 1.19 Nm): half-width 0.10 + 0.40 w -> w 0: 1.071-1.309, w 0.5: 0.833-1.547, w 1: 0.595-1.785 Nm")
    check(close(b("stick", "right_hip_yaw_joint", 1), (1.255, 3.765)) and len(t["stick"]) == 13,
          "stick right hip yaw (2.51 Nm) at w 1: x0.5-1.5 = 1.255-3.765 Nm; 13 joints (12 legs + torso), L and R their own values")
    check(close(b("gain", "left_knee_joint", 0), (0.94, 1.00)) and close(b("gain", "left_knee_joint", 0.5), (0.87, 1.15))
          and close(b("gain", "left_knee_joint", 1), (0.80, 1.30)),
          "gain knee: 0.97 +- 0.03 = 0.94-1.00 at w 0, 0.94 + 0.5 (0.80 - 0.94) = 0.87 .. 1.00 + 0.5 (1.30 - 1.00) = 1.15 at w 0.5, s8's 0.80-1.30 at w 1")
    check(close(b("gain", "right_hip_pitch_joint", 0.5), (0.94, 1.075)) and close(b("gain", "right_hip_pitch_joint", 1), (0.94, 1.15))
          and len(t["gain"]) == 12,
          "gain hip: s8's full 0.95-1.15 widened to contain w 0 -> 0.94-1.15; its LOW bound stays 0.94 at every w (0.95 > 0.94); 12 leg joints")
    d = lambda w: tuple(x * 5.0 for x in b("delay", "delay_steps", w))
    check(close(d(0), (6.5, 8.5)) and close(d(0.5), (3.25, 11.75)) and close(d(1), (0.0, 15.0)) and close(b("delay", "delay_steps", 0), (1.3, 1.7)),
          "delay (dt 5 ms): 7.5 +- 1.0 ms = 1.3-1.7 steps at w 0, 3.25-11.75 ms at w 0.5, 0-15 ms (s8's full) at w 1")
    check(close(b("com", "com_x", 0), (0.012, 0.018)) and close(b("com", "com_x", 0.5), (0.006, 0.024)) and close(b("com", "com_x", 1), (0.0, 0.03))
          and close(b("com", "mass", 0), (0.96, 0.97)) and close(b("com", "mass", 0.5), (0.945, 0.985)) and close(b("com", "mass", 1), (0.93, 1.0))
          and close(b("com", "com_y", 0.5), (-0.006, 0.006)),
          "com x 0.015 +- 0.003 -> 0.006-0.024 at w 0.5 -> 0-0.03 m; mass 0.965 +- 0.005 -> 0.945-0.985 -> 0.93-1.00; y centred on 0 (-0.006..0.006 at w 0.5)")
    check(close(b("misc", "armature:left_knee_joint", 0), (1.08, 1.12)) and close(b("misc", "armature:left_knee_joint", 0.5), (1.04, 1.16))
          and close(b("misc", "armature:left_knee_joint", 1), (1.0, 1.2)) and close(b("misc", "imu_pitch", 0), (-0.021, -0.014))
          and close(b("misc", "imu_pitch", 0.5), (-0.028, -0.007)) and close(b("misc", "imu_pitch", 1), (-0.035, 0.0)),
          "misc armature 1.10 +- 0.02 -> 1.04-1.16 at w 0.5 -> 1.0-1.2; IMU pitch -0.0175 +- 0.0035 -> -0.028..-0.007 -> -0.035..0 rad")
    nested = all(e[2] <= e[0] <= e[1] <= e[3] for ps in t.values() for e in ps.values())
    check(nested, f"every one of {sum(len(ps) for ps in t.values())} parameters nested lo1 <= lo0 <= hi0 <= hi1 (the range only widens with w)")
    pm = RA.table(("stick",), {"stick": {"centre": "pair_mean"}})["stick"]
    check(pm["left_knee_joint"] == pm["right_knee_joint"] and close(RA.bounds(pm["left_knee_joint"], 0), (1.962, 2.398)),
          "centre pair_mean: left = right (knee (1.97 + 2.39) / 2 = 2.18 -> 1.962-2.398 at w 0)")
    ov = RA.table(("delay",), {"delay": {"centre_ms": 8.0}})["delay"]["delay_steps"]
    check(close(RA.bounds(ov, 0), (1.4, 1.8)) and close(RA.bounds(ov, 1), (0.0, 3.0)), "override delay centre 8.0 ms -> 1.4-1.8 steps at w 0")
    check(refused(RA.table, ("stick",), {"stick": {"half0": 0.6}}) and refused(RA.table, ("stick",), {"stick": {"half1": 1.0}})
          and refused(RA.table, ("gain",), {"gain": {"centre": 0.9, "half0": 0.95}}) and refused(RA.table, ("bogus",))
          and refused(RA.merged, {"delay": {"centre": 7.5}}) and refused(RA.merged, {"com": {"centre": {"com_z": 0.0}}}),
          "refused: stick half0 > half1, a friction band reaching 0 (half1 1.0), a non-positive gain, an unknown group, an unknown key / entry")
    st = AS.AdrState(RA.GROUPS, t, 4, "cpu")
    ok = True
    for w in (0.0, 0.5, 1.0):
        for g in RA.GROUPS:
            st.w[g] = w
            lo, hi = st.bounds(g)
            ref = [RA.bounds(t[g][p], w) for p in st.params[g]]
            ok &= all(abs(float(lo[i]) - r[0]) < 1e-6 and abs(float(hi[i]) - r[1]) < 1e-6 for i, r in enumerate(ref))
    check(ok, "AdrState.bounds (torch float32) = adr_ranges.bounds within 1e-6 for every parameter at w 0 / 0.5 / 1")

    cs = RA.check_settings
    check(cs(RA.GROUPS, None, {}, None, False) == (RA.GROUPS, {g: 0.0 for g in RA.GROUPS}), "defaults accepted: every group from w 0")
    check(cs(("stick",), None, {"dr_gain": 1.0, "dr_delay": 1.0}, None, False)[0] == ("stick",),
          "a group NOT ADR-driven may keep its fixed s8 scale (stick ADR with dr_gain 1.0, dr_delay 1.0)")
    rej = [refused(cs, ("stick",), None, {}, 0.5, False), refused(cs, ("stick",), None, {}, None, True),
           refused(cs, ("stick",), None, {"dr_fric": 0.3}, None, False), refused(cs, ("gain",), None, {"dr_gain": 0.3}, None, False),
           refused(cs, ("delay",), None, {"dr_delay": 1.0}, None, False), refused(cs, ("com",), None, {"dr_com": 0.2}, None, False),
           refused(cs, ("misc",), None, {"dr_misc": 1.0}, None, False), refused(cs, (), None, {}, None, False),
           refused(cs, ("bogus",), None, {}, None, False), refused(cs, ("gain",), {"stick": 0.2}, {}, None, False),
           refused(cs, ("gain",), {"gain": 0.8}, {}, None, False, w_max=0.5), refused(cs, ("gain",), None, {}, None, False, p_boundary=1.0),
           refused(cs, ("gain",), None, {}, None, False, p_boundary=0.0), refused(cs, ("gain",), None, {}, None, False, t_lo=0.9, t_hi=0.9),
           refused(cs, ("gain",), None, {}, None, False, bogus=1)]
    check(all(rej), f"refused ({sum(rej)}/{len(rej)}): stick ADR + stick_scale 0.5, + stick_band, + dr_fric; gain / delay / com / misc ADR + "
                    "its s8 scale > 0; no group; an unknown group; adr_init for a non-ADR group or above w_max; p_boundary 1 or 0; "
                    "t_lo >= t_hi; an unknown setting")


# ── 2. draws ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_draws(RA, AS):
    print("2. the draws")
    t = RA.table()
    st = AS.AdrState(RA.GROUPS, t, 8, "cpu", p_boundary=0.25)
    for g in RA.GROUPS:
        st.w[g] = 0.5
    torch.manual_seed(1)
    n = 100_000
    k, side = st.assign(n)
    frac = float((k >= 0).float().mean())
    sig = math.sqrt(0.25 * 0.75 / n)
    check(abs(frac - 0.25) < 4 * sig, f"boundary share {frac:.4f} over 1e5 resets (p_b 0.25, 4 sigma = {4 * sig:.4f})")
    shares = [float((k == i).float().mean()) for i in range(5)]
    hi_share = float((side[k >= 0] == 1).float().mean())
    check(all(abs(s - 0.05) < 4 * math.sqrt(0.05 * 0.95 / n) for s in shares) and abs(hi_share - 0.5) < 4 * math.sqrt(0.25 / (0.25 * n)),
          f"each group's share {', '.join(f'{s:.4f}' for s in shares)} (p_b / 5 = 0.05); high side {hi_share:.4f} of the boundary envs")
    ok_on, ok_in, ok_other = True, True, True
    for gi, g in enumerate(RA.GROUPS):
        v = st.draw(g, k, side)
        lo, hi = st.bounds(g)
        mlo, mhi = (k == gi) & (side == 0), (k == gi) & (side == 1)
        ok_on &= torch.equal(v[mlo], lo.expand(int(mlo.sum()), -1)) and torch.equal(v[mhi], hi.expand(int(mhi.sum()), -1))
        rest = k != gi
        ok_in &= bool(((v[rest] >= lo) & (v[rest] <= hi)).all())
        other = (k >= 0) & (k != gi)                                       # boundary envs of ANOTHER group: inside, not pinned
        ok_other &= bool((((v[other] > lo) & (v[other] < hi)).float().mean() > 0.99))
    check(ok_on, "boundary envs: every parameter of their group EXACTLY on lo(w) (side lo) or hi(w) (side hi), torch.equal, all 5 groups")
    check(ok_in, "every other env: every parameter inside [lo(w), hi(w)], all 5 groups")
    check(ok_other, "a boundary env of one group draws every OTHER group inside its range (> 99 % strictly inside, i.e. not pinned)")
    v = st.draw("stick", torch.full((n,), -1), torch.zeros(n, dtype=torch.long))
    li, ri = st.params["stick"].index("left_ankle_pitch_joint"), st.params["stick"].index("right_ankle_pitch_joint")
    c = float(torch.corrcoef(torch.stack([v[:, li], v[:, ri]]))[0, 1])
    lo, hi = st.bounds("stick")
    u = (v[:, li] - lo[li]) / (hi[li] - lo[li])
    check(abs(c) < 0.02 and abs(float(u.mean()) - 0.5) < 0.01 and abs(float(u.var()) - 1 / 12) < 0.003,
          f"left and right ankle pitch drawn independently (corr {c:+.4f}); uniform inside (mean {float(u.mean()):.4f}, var {float(u.var()):.4f} vs 1/12)")


# ── 3. state machine ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
def make(AS, RA, n_env=64, **kw):
    s = dict(n_buffer=8, t_hi=0.9, t_lo=0.6, delta=0.05)
    s.update(kw)
    return AS.AdrState(RA.GROUPS, RA.table(), n_env, "cpu", **s)


def feed(st, g, side, perfs):
    c = 2 * st.groups.index(g) + (0 if side == "lo" else 1)
    return [d for p in perfs if (d := st.record(c, p)) is not None]


def test_state(RA, AS):
    print("3. the state machine")
    st = make(AS, RA, init={"stick": 0.30})
    d = feed(st, "stick", "lo", [1] * 8)
    check(st.w["stick"] == 0.35 and d == [("stick", "lo", 1.0, 0.30, 0.35)] and st.buf_n[0] == 0 and st.last_gate[0] == 1.0,
          "8 of 8 boundary episodes pass (mean 1.0 >= 0.9) -> stick w 0.30 -> 0.35, buffer cleared, last gate 1.0")
    feed(st, "stick", "lo", [0] * 8)
    check(st.w["stick"] == 0.30 and st.n_shrink["stick"] == 1, "8 of 8 fail (mean 0 <= 0.6) -> w 0.35 -> 0.30")
    feed(st, "stick", "lo", [1] * 6 + [0] * 2)
    check(st.w["stick"] == 0.30 and st.last_gate[0] == 0.75 and st.buf_n[0] == 0, "6 of 8 (0.75, between 0.6 and 0.9) -> hold at 0.30, buffer cleared")
    st = make(AS, RA)
    feed(st, "gain", "hi", [0] * 8)
    check(st.w["gain"] == 0.0, "shrink at w_min 0 stays 0 (clamp)")
    feed(st, "gain", "hi", [1] * (8 * 25))
    check(st.w["gain"] == 1.0 and st.n_widen["gain"] == 25, f"25 widenings from 0 by 0.05 land on exactly 1.0 and stay (clamp), w = {st.w['gain']!r}")
    st = make(AS, RA, w_min=0.2, w_max=0.4, init={"delay": 0.2})
    feed(st, "delay", "lo", [1] * 40)
    w_hi = st.w["delay"]
    feed(st, "delay", "lo", [0] * 40)
    check(w_hi == 0.4 and st.w["delay"] == 0.2, "a custom clamp [0.2, 0.4]: five widenings stop at 0.4, five shrinks at 0.2")
    st = make(AS, RA)
    d = feed(st, "com", "hi", [1] * (2 * 8 + 3))
    check(len(d) == 2 and st.buf_n[2 * 3 + 1] == 3, "19 episodes into one buffer = exactly 2 decisions of 8 episodes, 3 left in the buffer")
    st = make(AS, RA, init={"gain": 0.5})
    feed(st, "gain", "hi", [1] * 7)
    feed(st, "gain", "lo", [0] * 8)
    gi = st.groups.index("gain")
    check(st.w["gain"] == 0.45 and st.buf_n[2 * gi + 1] == 7 and st.buf_n[2 * gi] == 0 and all(st.buf_n[i] == 0 for i in range(10) if i // 2 != gi),
          "buffers independent: gain lo (8 fails) shrinks 0.5 -> 0.45 while gain hi keeps its 7 passes; no other buffer touched")
    st = make(AS, RA)
    feed(st, "misc", "lo", [1] * 40)
    mi = st.groups.index("misc")
    check(st.w["misc"] == 0.25 and st.buf_n[2 * mi + 1] == 0 and st.n_decisions == 5,
          "no freeze: only the low side ever fills (the high side gets nothing) -> 5 decisions from it alone, misc w 0 -> 0.25")

    # the gate on the real end_episodes path
    N = 4000
    st = make(AS, RA, n_env=N, n_buffer=50, nominal_window=100, rho=0.85)
    ids = torch.arange(N)
    k = torch.full((N,), -1); s = torch.zeros(N, dtype=torch.long)
    k[:1000] = 0; s[:500] = 1                                    # 1000 stick boundary envs (500 hi, 500 lo), 3000 nominal
    st.begin_episodes(ids, k, s, torch.ones(N, dtype=torch.bool))
    q = torch.full((N,), 0.8); to = torch.ones(N, dtype=torch.bool)
    st.end_episodes(ids, to, q)
    check(st.nominal_q is not None and abs(st.nominal_q - 0.8) < 1e-6 and st.skipped == 1000 and st.buf_n[0] == 0,
          "first batch: q_nom does not exist yet -> the 1000 boundary episodes are skipped (not scored); q_nom := 0.8 from the 3000 nominal")
    st.begin_episodes(ids, k, s, torch.zeros(N, dtype=torch.bool))
    st.end_episodes(ids, to, q)
    check(st.buf_n[0] == 0 and st.buf_n[1] == 0 and abs(st.nominal_q - 0.8) < 1e-6, "invalid episodes (valid False: the initial reset) are not scored, nominal not moved")
    st.begin_episodes(ids, k, s, torch.ones(N, dtype=torch.bool))
    q2 = q.clone(); q2[3000:] = 0.5
    st.end_episodes(ids[3000:], to[3000:], q2[3000:])
    want = 0.5 + (1 - 1 / 100) ** 1000 * (0.8 - 0.5)
    check(abs(st.nominal_q - want) < 1e-6, f"nominal running mean: 1000 nominal episodes at 0.5 on q_nom 0.8 -> 0.5 + 0.99^1000 x 0.3 = {want:.6f}")
    st = make(AS, RA, n_env=N, n_buffer=50, nominal_window=100, rho=0.85)
    st.nominal_q = 0.8
    st.begin_episodes(ids, k, s, torch.ones(N, dtype=torch.bool))
    to2 = to.clone(); to2[:1000] = False
    d = st.end_episodes(ids, to2, torch.full((N,), 0.9))
    check(st.w["stick"] == 0.0 and st.n_widen["stick"] == 0 and len(d) == 20 and all(x[2] == 0.0 for x in d),
          "time-out required: 1000 boundary episodes tracking ABOVE the nominal but ending by a fall score 0 (20 decisions of 50, all mean 0)")

    # relative gate under a MOVING nominal: down (the command curriculum makes tracking harder) and up
    def drift(q_from, q_to, ratio, steps=40):
        st = make(AS, RA, n_env=N, n_buffer=50, nominal_window=200, rho=0.85)
        absolute_pass = []
        q_abs = 0.85 * q_from                                       # an ABSOLUTE gate frozen at the start's nominal
        for i in range(steps):
            qn = q_from + (q_to - q_from) * i / (steps - 1)
            st.begin_episodes(ids, k, s, torch.ones(N, dtype=torch.bool))
            qq = torch.full((N,), qn); qq[:1000] = ratio * qn
            st.end_episodes(ids, to, qq)
            absolute_pass.append(ratio * qn >= q_abs)
        return st, sum(absolute_pass) / len(absolute_pass)
    st, ab = drift(0.8, 0.3, 0.95)
    check(st.w["stick"] == 1.0 and ab < 0.5,
          f"nominal DRIFTING DOWN 0.8 -> 0.3, boundary at 0.95 x nominal: the relative gate widens to 1.0 (no freeze); an absolute gate at "
          f"0.85 x 0.8 would pass only {ab:.2f} of the batches")
    st, ab = drift(0.3, 0.8, 0.7)
    check(st.w["stick"] == 0.0 and st.n_widen["stick"] == 0 and ab > 0.5,
          f"nominal RISING 0.3 -> 0.8, boundary at 0.70 x nominal: the relative gate never widens (no flood); an absolute gate at 0.85 x 0.3 "
          f"would pass {ab:.2f} of the batches")
    st = make(AS, RA, n_env=N, n_buffer=50, nominal_window=100, rho=0.85)
    st.nominal_q = 0.8
    st.begin_episodes(ids, k, s, torch.ones(N, dtype=torch.bool))
    qq = torch.full((N,), 0.8); qq[1000:1300] = 0.6                  # 300 of the 3000 nominal episodes below 0.85 x 0.8 = 0.68
    st.end_episodes(ids, to, qq)
    check(abs(st.nominal_pass - 0.9) < 1e-6, f"nominal_pass (the control: the same gate on nominal episodes) = 2700 / 3000 = {st.nominal_pass:.3f}")


# ── 4. checkpoint ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_checkpoint(RA, AS, A, tmp):
    print("4. the checkpoint")
    st = make(AS, RA, init={"stick": 0.1})
    feed(st, "stick", "lo", [1] * 8 + [1] * 3)
    feed(st, "delay", "hi", [0] * 8 + [0, 1])
    st.nominal_q = 0.7
    sd = st.state_dict()
    torch.save({"infos": {"adr": sd}}, f"{tmp}/ck.pt")
    back = torch.load(f"{tmp}/ck.pt", weights_only=True)["infos"]["adr"]
    st2 = make(AS, RA)
    msg = st2.load_state_dict(back)
    check(st2.w == st.w and st2.buf_n == st.buf_n and st2.buf_s == st.buf_s and st2.last_gate == st.last_gate
          and st2.n_widen == st.n_widen and st2.n_shrink == st.n_shrink and st2.n_decisions == st.n_decisions and st2.nominal_q is None,
          f"round trip through torch.save / torch.load(weights_only=True): widths {st2.w['stick']:g} / {st2.w['delay']:g}, buffers, last "
          f"gates, counters equal; q_nom NOT restored (re-estimated)")
    st3 = make(AS, RA, init={"gain": 0.2})
    for x in (None, {}):
        st3.load_state_dict(x)
    check(st3.w == {g: (0.2 if g == "gain" else 0.0) for g in RA.GROUPS}, "a state-less parent (None / {}) -> every group at adr_init (gain 0.2, the rest 0)")
    part = dict(sd); part["w"] = {"stick": 0.6}
    st4 = make(AS, RA, init={"com": 0.15})
    st4.load_state_dict(part)
    check(st4.w["stick"] == 0.6 and st4.w["com"] == 0.15 and st4.w["gain"] == 0.0, "a partial state: stick restored 0.6, groups not in it at adr_init (com 0.15)")
    st5 = make(AS, RA, n_buffer=16)
    m5 = st5.load_state_dict(sd)
    check(st5.w["stick"] == st.w["stick"] and sum(st5.buf_n) == 0 and "buffers cleared" in m5, "n_buffer changed 8 -> 16: widths restored, buffers cleared")
    bad = dict(sd); bad["version"] = 99
    check(refused(make(AS, RA).load_state_dict, bad), "a state of another version refused")

    # the REAL rsl_rl checkpoint path through attach_to_runner
    try:
        from rsl_rl.runners import OnPolicyRunner
    except Exception as e:                                                 # noqa: BLE001
        print(f"  SKIP rsl_rl not importable here ({type(e).__name__}): the OnPolicyRunner save / load part")
        return
    class StubAlg:
        def save(self):
            return {"actor_state_dict": {}}
        def load(self, loaded, load_cfg, strict):
            return True
    runner = SimpleNamespace(alg=StubAlg(), current_learning_iteration=7, logger=SimpleNamespace(save_model=lambda *a: None))
    runner.save = lambda path, infos=None: OnPolicyRunner.save(runner, path, infos)
    runner.load = lambda path: OnPolicyRunner.load(runner, path)
    env = stub_env(AS, RA, A, n=16, init={"stick": 0.25})
    redraws = []
    A.adr_reset = lambda e, ids, **p: redraws.append(ids)
    msg = A.attach_to_runner(env, runner, None, False)
    check(msg == "" and not redraws, "scratch run: no restore, no redraw; runner.save wrapped")
    env.adr.w["stick"] = 0.55
    runner.save(f"{tmp}/model_7.pt")
    infos = OnPolicyRunner.load(runner, f"{tmp}/model_7.pt")
    check(isinstance(infos, dict) and infos["adr"]["w"]["stick"] == 0.55, "the REAL OnPolicyRunner.save writes infos['adr'] (stick w 0.55) and .load returns it")
    env2 = stub_env(AS, RA, A, n=16, init={"stick": 0.25})
    r2 = SimpleNamespace(**vars(runner)); r2.save = lambda path, infos=None: OnPolicyRunner.save(r2, path, infos)
    msg = A.attach_to_runner(env2, r2, infos, True)
    check(env2.adr.w["stick"] == 0.55 and redraws == [None] and "restored" in msg, f"resume: w restored 0.55 and EVERY env redrawn once ({msg[:60]}...)")
    env3 = stub_env(AS, RA, A, n=16, init={"stick": 0.25})
    A.attach_to_runner(env3, SimpleNamespace(save=lambda p, i=None: None), {"some": "infos"}, True)
    check(env3.adr.w["stick"] == 0.25, "warm start from a non-ADR parent (infos without 'adr') -> adr_init 0.25")
    env4 = stub_env(AS, RA, A, n=16, init={"stick": 0.25}, restore=False)
    A.attach_to_runner(env4, SimpleNamespace(save=lambda p, i=None: None), infos, True)
    check(env4.adr.w["stick"] == 0.25, "adr_restore False: the checkpoint's 0.55 ignored, adr_init 0.25")
    check(A.attach_to_runner(SimpleNamespace(), runner, infos, True) is None, "an env without ADR: attach_to_runner returns None and wraps nothing")


# ── 5. the glue on a stub env ──────────────────────────────────────────────────────────────────────────────────────────────────────
def stub_env(AS, RA, A, n=8, init=None, restore=True, **settings):
    s = dict(RA.SETTINGS); s.update(settings)
    params = {"groups": list(RA.GROUPS), "table": RA.table(), "init": dict(init or {}), "settings": s, "track_term": "track_lin_vel_xy",
              "static_ratio": 1.0, "restore": restore, "asset_cfg": SimpleNamespace(name="robot")}
    env = SimpleNamespace(num_envs=n, device="cpu", step_dt=0.02, common_step_counter=0, max_episode_length=3000,
                          episode_length_buf=torch.zeros(n, dtype=torch.long),
                          event_manager=SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(params=params)))
    A.get_adr(env)
    return env


def test_glue(RA, AS, A):
    print("5. the glue (mdp/adr.py) on a stub env")
    spec = importlib.util.spec_from_file_location("adrpkg.adr", PKG / "mdp/adr.py")
    A = importlib.util.module_from_spec(spec); sys.modules["adrpkg.adr"] = A; spec.loader.exec_module(A)   # fresh (section 4 patched it)
    written = {}
    A.write_group = lambda env, a, g, ids, vals: written.__setitem__(g, (ids.clone(), vals.clone()))
    A._proof = lambda *a, **k: None
    n = 8
    env = stub_env(AS, RA, A, n=n, init={"gain": 0.5}, p_boundary=0.5)
    p = env.event_manager.get_term_cfg("adr").params
    A.adr_reset(env, None, **p)
    a = env.adr
    check(not bool(a.env_valid.any()) and set(written) == set(RA.GROUPS) and len(written["gain"][0]) == n,
          "initial reset (episode length 0): all 8 envs drawn in all 5 groups, none valid for the gate (a partial first episode)")
    env.episode_length_buf[:] = torch.tensor([3000, 0, 150, 0, 0, 0, 0, 0])
    A.adr_reset(env, torch.tensor([0, 2]), **p)
    check(written["gain"][0].tolist() == [0, 2] and a.env_valid.tolist() == [True, False, True] + [False] * 5,
          "a reset of envs 0 and 2 inside the run: only those two drawn and written, both valid")
    gi = a.groups.index("gain")
    lo, hi = a.bounds("gain")
    v = written["gain"][1]
    kk, ss = a.env_group[torch.tensor([0, 2])], a.env_side[torch.tensor([0, 2])]
    ok = all((torch.equal(v[i], lo) if ss[i] == 0 else torch.equal(v[i], hi)) if kk[i] == gi else bool(((v[i] >= lo) & (v[i] <= hi)).all())
             for i in range(2))
    check(ok, "the values handed to the writer: a gain boundary env exactly on its bound, the others inside")
    # adr_gate: q = episode_sum / (weight x step_dt x L)
    w, dt = 8.3361, 0.02
    sums = torch.zeros(n); sums[0] = 0.75 * w * dt * 3000; sums[2] = 0.40 * w * dt * 150
    env.reward_manager = SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(weight=w), _episode_sums={"track_lin_vel_xy": sums})
    env.termination_manager = SimpleNamespace(time_outs=torch.tensor([True, False, False] + [False] * 5))
    a.env_group[:] = -1                                                    # both nominal for this check
    seen = {}
    real_end = a.end_episodes
    a.end_episodes = lambda ids, to, q: (seen.update(q=q.clone(), to=to.clone()), real_end(ids, to, q))[1]
    log = A.adr_gate(env, torch.tensor([0, 2]))
    check(torch.allclose(seen["q"], torch.tensor([0.75, 0.40])) and seen["to"].tolist() == [True, False],
          f"adr_gate: q = sum / (w {w} x dt {dt} x L): env 0 (3000 steps, time-out) 0.750, env 2 (150 steps, a fall) 0.400")
    check(abs(a.nominal_q - 0.75) < 1e-6, "q_nom from the TIMED-OUT nominal episode only (0.75; the fall is not in it)")
    check(log["gain_w"] == 0.5 and log["stick_lo_fill"] == 0.0 and log["gain_hi_gate"] == -1.0 and "nominal_pass" in log and len(log) == 27,
          f"the log dict: 27 keys (5 x w, 10 x fill, 10 x last gate, nominal_q, nominal_pass) -> Curriculum/adr/<key>; gain_w {log['gain_w']}")
    check(A.adr_gate(env, slice(None)) == a.log_dict(), "compute(env_ids=None) on a resume (a slice): nothing scored, the log returned")
    T, N = 3000, 8192
    f = AS.fill_steps(256, 5, T, 0.25, N)
    check(abs(f - 3750.0) < 1e-9, f"fill rate at the training scale: 256 x 2 x 5 x 3000 / (0.25 x 8192) = {f:.0f} env steps = {f / 24:.1f} "
                                  "iterations per (group, side) decision")


def main():
    torch.set_default_dtype(torch.float32)
    RA, AS, A = load()
    test_ranges(RA, AS)
    test_draws(RA, AS)
    test_state(RA, AS)
    with tempfile.TemporaryDirectory(prefix="test_adr_") as tmp:
        test_checkpoint(RA, AS, A, tmp)
    test_glue(RA, AS, A)
    print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAIL(S):\n  " + "\n  ".join(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
