"""study s11 terms and gene, unit tests (no simulator, 2026-12-22): the REAL mdp/s11.py, mdp/s10.py, mdp/s9.py, robots/h1_2/s9/s10/s11_env_cfg.py
imported through test_s10_terms.py's stub package (isaaclab stubbed: the base level and unrotated, so the heading frame = the world frame),
plus the REAL lm7j.slew_dec_ramp compiled alone from its source. A stub scene drives the terms step by step: the command, the feet's air and
contact clocks (as Isaac Lab's ContactSensor keeps them), the feet's positions and vertical speeds, every body's CoM. Checks:
  1. com_hold_stop: 0 standing at c0, 0 within the 0.02 m allowance; the robot's +0.50 hold (0.073 m behind) = 0.053 per step; 0 under a
     command, 0 with a foot in the air, 0 inside one step (0.375 s) of a real touchdown, half at 0.5625 s; capped at 0.10; sideways counts;
     NaN -> finite.
  2. capture_step: a catch step that puts the feet back under the held CoM pays the removed hinge once, at the touchdown (0.053 m =
     weight x 0.053); a step that leaves the offset, a step that makes it worse, a flicker, a step under a command: 0; capped at 0.10 per
     touchdown; never negative.
  3. touchdown_speed: a landing at 0.4 m/s down = 0.16 per landing (weight x 0.16), both feet add, an upward-moving foot 0, a foot staying
     down 0, the episode's first step 0, capped at 2 m/s.
  4. feet_width_hold_blend: blend 0 = lm7j.feet_width_hold_standing's kernel on the stop's anchor, blend 1 = s7.feet_width_hold_nominal's
     (0.32 m), 0.5 = the midpoint anchor; 0 walking; no anchor: 0 (blend < 1) / the nominal (blend 1).
  5. the gene: study_s11() = study_s10 at s10_t90's eight values BIT FOR BIT (every reward term, the sr call, the bank, the ADR, the slew
     curriculum); each lever touches only its own keys (energy_slow = s10's own lever at the value: only rewards.energy's slow_scale); the off thresholds; out-of-range and non-parent underneath refused; P0 = the
     signature; PARENT = the milestone's overrides.json (when beside this checkout).
  6. the slew ramp the stop_dec gene writes, through the REAL slew_dec_ramp: 0.5 at the resume tick and through the critic warm-up, d at
     the ramp's end, the midpoint halfway; the wz axis at 2d.
Usage: python -I scripts/test_s11_terms.py   (any python with torch)   -> "ALL PASS"
"""
import ast
import importlib
import importlib.util
import inspect
import json
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("test_s10_terms_by_path", HERE / "test_s10_terms.py")
T10 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T10)

REPO, PKG, AIL = T10.REPO, T10.PKG, T10.AIL
DT = T10.DT
FAILS = []
LF, RF = 5, 9                       # the feet in T10.ROBOT_BODIES
SENSOR_L, SENSOR_R = 2, 0           # ... and in T10.SENSOR_BODIES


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
    L7I, S9, S10, G9, G10, mdp = T10.load()
    # the parent terms the s11 gene asserts on: sentinels for lm7j's slew ramp and width hold (the stub's lm7j has neither), s7's stand
    mdp.slew_dec_ramp = lambda env, env_ids, **kw: None
    mdp.feet_width_hold_standing = lambda env, asset_cfg, std=0.03, command_name="base_velocity", cmd_thr=0.03: None
    mdp.S7_NOMINAL_STAND = ((0.01, 0.16), (0.01, -0.16))
    S11 = importlib.import_module("unitree_rl_lab.tasks.locomotion.mdp.s11")
    G11 = importlib.import_module("unitree_rl_lab.tasks.locomotion.robots.h1_2.s11_env_cfg")
    return S9, S10, S11, G10, G11, mdp


# ── the stub scene ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
class Rig:
    """T10.make_env + a contact clock per sensor body and a per-step setter for the CoM, the feet and the feet's vertical speeds"""

    def __init__(self, n):
        self.env, self.data, self.sensor = T10.make_env(n)
        self.n = n
        self.walker = T10.Walker(self.sensor, n)
        self.sensor.data.current_contact_time = torch.zeros(n, len(T10.SENSOR_BODIES))
        self.ct = torch.zeros(n, 2)                                   # (left, right)

    def step(self, cmd, up, com, feet, vz=None, reset=None):
        """cmd (n, 3); up (n, 2) bool; com (n, 3) the whole-body CoM (every body's CoM there: equal masses); feet (n, 2, 3); vz (n, 2)"""
        T10.tick(self.env, reset)
        if reset is not None:
            self.walker.reset(reset)
            self.ct[reset] = 0.0
        self.env.cmd = torch.as_tensor(cmd, dtype=torch.float32).reshape(self.n, 3).clone()
        up = torch.as_tensor(up, dtype=torch.bool).reshape(self.n, 2)
        self.walker.step(up)
        self.ct = torch.where(up, torch.zeros_like(self.ct), self.ct + DT)
        d = self.sensor.data.current_contact_time
        d[:, SENSOR_L], d[:, SENSOR_R] = self.ct[:, 0], self.ct[:, 1]
        self.data.body_com_pos_w[:] = torch.as_tensor(com, dtype=torch.float32).reshape(self.n, 1, 3)
        f = torch.as_tensor(feet, dtype=torch.float32).reshape(self.n, 2, 3)
        self.data.body_pos_w[:, LF], self.data.body_pos_w[:, RF] = f[:, 0], f[:, 1]
        v = torch.zeros(self.n, 2) if vz is None else torch.as_tensor(vz, dtype=torch.float32).reshape(self.n, 2)
        self.data.body_lin_vel_w[:, LF, 2], self.data.body_lin_vel_w[:, RF, 2] = v[:, 0], v[:, 1]


FEET0 = torch.tensor([[0.0, 0.16, 0.0], [0.0, -0.16, 0.0]])


def com_at(x, y=0.0):
    return torch.tensor([x, y, 0.9])


# ── 1. com_hold_stop ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_com_hold(S11):
    print("1. com_hold_stop")
    x0 = S11.S11_X0
    # env 0: zero command, both down, the CoM at c0 -> 0; then 0.015 m behind (inside the allowance) -> 0; then 0.073 m behind -> 0.073 - allow
    # env 1: the same 0.073 m offset under vx +0.30: 0
    # env 2: the 0.073 m offset, the left foot up from k=10 (a held foot): 0 while it is up
    # env 3: the 0.073 m offset; a real step (0.3 s air) lands at k=40: 0 up to 0.375 s after it (k 40..58), w 0.5 at k 68 (0.5625 s), full from 78
    # env 4: 0.5 m off (capped at 0.10); env 5: 0.05 m sideways (y) -> 0.05 - allow; env 6: NaN in the CoM -> finite, 0
    n, steps = 7, 100
    H = 0.073 - S11.S11_ALLOW_M
    R = Rig(n)
    out = []
    for k in range(steps):
        cmd = torch.zeros(n, 3)
        cmd[1, 0] = 0.30
        up = torch.zeros(n, 2, dtype=torch.bool)
        up[2, 0] = k >= 10
        up[3, 1] = 25 <= k < 40
        com = torch.stack([com_at(x0 + (0.0 if k < 5 else (-0.015 if k < 10 else -0.073)))] + [com_at(x0 - 0.073)] * 3
                          + [com_at(x0 - 0.5), com_at(x0, 0.05), com_at(x0)])
        if k == 50:
            com[6, 0] = float("nan")
        R.step(cmd, up, com, FEET0.repeat(n, 1, 1))
        out.append(S11.com_hold_stop(R.env).clone())
    r = torch.stack(out)
    check(float(r[:5, 0].abs().max()) == 0.0 and float(r[5:10, 0].abs().max()) == 0.0,
          f"standing at c0 and 15 mm off (inside the {1e3 * S11.S11_ALLOW_M:.0f} mm allowance) at a zero command: 0")
    check(abs(float(r[20, 0]) - H) < 1e-5, f"the robot's +0.50 hold, 73 mm behind, both down, settled, zero command: {float(r[20, 0]):.4f} "
          f"= 0.073 - {S11.S11_ALLOW_M} m per step (at com_hold_w -60: {60 * H:.2f} /s)")
    check(float(r[:, 1].abs().max()) == 0.0, "the same offset under vx +0.30: 0 (the zero-command gate)")
    check(float(r[10:, 2].abs().max()) == 0.0, "the same offset with a foot held up: 0 (both feet down only)")
    w68 = (28 * DT - 0.375) / 0.375                                       # k=68: 0.56 s since the landing -> w 0.493
    w_ok = float(r[40:59, 3].abs().max()) == 0.0 and abs(float(r[68, 3]) - w68 * H) < 1e-4 and abs(float(r[78, 3]) - H) < 1e-5
    check(float(r[25:40, 3].abs().max()) == 0.0 and w_ok,
          f"a real step (0.30 s air, lands k=40): 0 in the air and up to 0.375 s after the landing, {float(r[68, 3]):.4f} at 0.56 s "
          f"(w {w68:.3f}), {float(r[78, 3]):.4f} from 0.75 s (s10's stance weight)")
    check(abs(float(r[20, 4]) - S11.S11_HOLD_CAP_M) < 1e-6, f"0.5 m off: capped at {S11.S11_HOLD_CAP_M} m")
    check(abs(float(r[20, 5]) - (0.05 - S11.S11_ALLOW_M)) < 1e-5, f"50 mm SIDEWAYS: {float(r[20, 5]):.4f} (the planar distance)")
    check(bool(torch.isfinite(r).all()) and float(r[50, 6]) == 0.0, "NaN in the CoM: finite, 0")


# ── 2. capture_step ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_capture(S11):
    print("2. capture_step")
    x0 = S11.S11_X0
    # every env: zero command, the CoM held 0.073 m behind c0 (h = 0.073 - allow), the right foot lifts at k=30 for 0.30 s (lands k=45)
    # env 0: the catch step: the right foot lands 0.146 m back -> the ankle midpoint 0.073 back -> h 0: pays h at k=45, once
    # env 1: the right foot lands where it was: h unchanged -> 0
    # env 2: the right foot lands 0.10 m FORWARD -> h grows -> 0 (never charges)
    # env 3: a flicker (0.06 s air) with the catch placement -> no real touchdown -> 0
    # env 4: env 0's catch step under vx -0.30 -> 0
    # env 5: the CoM 0.40 m behind (h capped 0.10), the catch puts it under the feet -> 0.10 (cap)
    n, steps = 6, 70
    H = 0.073 - S11.S11_ALLOW_M
    R = Rig(n)
    out = []
    for k in range(steps):
        cmd = torch.zeros(n, 3)
        cmd[4, 0] = -0.30
        up = torch.zeros(n, 2, dtype=torch.bool)
        for e in (0, 1, 2, 4, 5):
            up[e, 1] = 30 <= k < 45
        up[3, 1] = 30 <= k < 33
        com = torch.stack([com_at(x0 - 0.073)] * 5 + [com_at(x0 - 0.40)])
        feet = FEET0.repeat(n, 1, 1).clone()
        if k >= 45:
            feet[0, 1, 0] = feet[4, 1, 0] = -0.146
            feet[2, 1, 0] = 0.10
            feet[5, 1, 0] = -0.80
        if k >= 33:
            feet[3, 1, 0] = -0.146
        R.step(cmd, up, com, feet)
        out.append(S11.capture_step(R.env).clone())
    r = torch.stack(out) * DT                                             # weight x f x dt per unit weight = the amount per step
    check(abs(float(r[45, 0]) - H) < 1e-5 and abs(float(r[:, 0].sum()) - H) < 1e-5,
          f"the catch step under the held CoM: {float(r[45, 0]):.4f} at the touchdown and nothing else (= weight x {H:.3f} m)")
    check(float(r[:, 1].abs().max()) == 0.0, "a step that leaves the offset: 0")
    check(float(r[:, 2].abs().max()) == 0.0 and float(r.min()) >= 0.0, "a step that makes it worse: 0 (never charges; no env negative)")
    check(float(r[:, 3].abs().max()) == 0.0, "a 0.06 s flicker with the catch placement: 0 (not a real touchdown)")
    check(float(r[:, 4].abs().max()) == 0.0, "the catch step under vx -0.30: 0 (zero command only)")
    check(abs(float(r[45, 5]) - S11.S11_CAPTURE_CAP_M) < 1e-6,
          f"0.40 m behind, caught: {float(r[45, 5]):.3f} = the cap (capture_w 20: at most 2.0 per touchdown < 3.98, the cheapest step's cost)")


# ── 3. touchdown_speed ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_touchdown_speed(S11):
    print("3. touchdown_speed")
    # env 0: the right foot up k=10..24, descending at 0.4 m/s on its last air step (k=24), lands k=25 -> 0.16 per landing at k=25
    # env 1: both feet land together at k=25 at 0.3 m/s -> 2 x 0.09
    # env 2: the right foot lands while moving UP (+0.2 m/s) -> 0
    # env 3: both feet down throughout, a vertical jitter of 0.4 m/s -> 0 (no landing)
    # env 4: the right foot lands at 3 m/s -> capped at 2 m/s -> 4.0
    # env 5: reset at k=25 (the episode's first step) with env 0's landing -> 0
    n, steps = 6, 40
    R = Rig(n)
    out = []
    for k in range(steps):
        up = torch.zeros(n, 2, dtype=torch.bool)
        for e in (0, 2, 4, 5):
            up[e, 1] = 10 <= k < 25
        up[1, :] = 10 <= k < 25
        vz = torch.zeros(n, 2)
        if k == 24:
            vz[0, 1], vz[1, :], vz[2, 1], vz[4, 1], vz[5, 1] = -0.4, -0.3, 0.2, -3.0, -0.4
        vz[3, :] = -0.4 if k % 2 else 0.4
        R.step(torch.zeros(n, 3), up, torch.stack([com_at(0.0)] * n), FEET0.repeat(n, 1, 1), vz=vz, reset=[5] if k == 25 else None)
        out.append(S11.touchdown_speed(R.env).clone())
    r = torch.stack(out) * DT
    check(abs(float(r[25, 0]) - 0.16) < 1e-5 and abs(float(r[:, 0].sum()) - 0.16) < 1e-5,
          f"a landing at 0.4 m/s down: {float(r[25, 0]):.4f} per landing, once (land_speed_w -2: -0.32)")
    check(abs(float(r[25, 1]) - 0.18) < 1e-5, f"both feet at 0.3 m/s: {float(r[25, 1]):.4f} = 2 x 0.09")
    check(float(r[:, 2].abs().max()) == 0.0, "a foot landing while moving up: 0")
    check(float(r[:, 3].abs().max()) == 0.0, "both feet down, vertical jitter, no landing: 0")
    check(abs(float(r[25, 4]) - 4.0) < 1e-5, f"a 3 m/s landing: capped at 2 m/s -> {float(r[25, 4]):.2f}")
    check(float(r[:, 5].abs().max()) == 0.0, "a landing on the episode's first step (a reset): 0")


# ── 4. feet_width_hold_blend ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_width(S11):
    print("4. feet_width_hold_blend")
    n = 4
    env, _, _ = T10.make_env(n)
    w = torch.tensor([0.25, 0.32, 0.285, 0.25])
    S11._lateral_sep = lambda env, asset_cfg: w
    env.cmd = torch.zeros(n, 3)
    env.cmd[3, 0] = 0.3
    std = 0.03
    k = lambda e: torch.exp(-e * e / (std * std))                         # noqa: E731
    no_anchor0 = S11.feet_width_hold_blend(env, "feet", std=std, target=0.32, blend=0.0)
    no_anchor1 = S11.feet_width_hold_blend(env, "feet", std=std, target=0.32, blend=1.0)
    check(float(no_anchor0.abs().max()) == 0.0 and torch.allclose(no_anchor1, k(w - 0.32) * torch.tensor([1.0, 1, 1, 0])),
          "no anchor yet: blend 0 = 0 (lm7j's), blend 1 = the nominal kernel")
    env.spawn_feet_width = torch.tensor([0.25, 0.25, 0.25, 0.25])
    r0 = S11.feet_width_hold_blend(env, "feet", std=std, target=0.32, blend=0.0)
    r1 = S11.feet_width_hold_blend(env, "feet", std=std, target=0.32, blend=1.0)
    rh = S11.feet_width_hold_blend(env, "feet", std=std, target=0.32, blend=0.5)
    gate = torch.tensor([1.0, 1, 1, 0])
    check(torch.allclose(r0, k(w - 0.25) * gate), f"blend 0 = lm7j.feet_width_hold_standing (anchor = the stop's 0.25 m): {r0.tolist()}")
    check(torch.allclose(r1, k(w - 0.32) * gate), f"blend 1 = s7.feet_width_hold_nominal (0.32 m): {r1.tolist()}")
    check(torch.allclose(rh, k(w - 0.285) * gate) and abs(float(rh[2]) - 1.0) < 1e-6,
          "blend 0.5: the anchor at the midpoint 0.285 m (a stand there pays 1); walking: 0")


# ── 5. the gene ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def foot_stance_stub(env):
    return None


def stub_cfg(mdp):
    cfg = T10.stub_cfg(mdp)
    T = lambda func, weight, **params: SimpleNamespace(func=func, weight=weight, params=dict(params))   # noqa: E731
    cfg.rewards.feet_width_hold_standing = T(mdp.feet_width_hold_standing, 3.0, asset_cfg="feet", std=0.03, command_name="base_velocity", cmd_thr=0.03)
    cfg.rewards.foot_stance_tracking = T(foot_stance_stub, 3.0, nominal_stand=([0.01, 0.16], [0.01, -0.16]), std=0.08)
    cfg.curriculum = SimpleNamespace(slew_dec=SimpleNamespace(func=mdp.slew_dec_ramp, params=dict(command_name="base_velocity", dec_from=(1.0, 1.0, 2.0),
                                                                                                 dec_to=(0.5, 0.5, 1.0), start_step=3208632, ramp_steps=48000)))
    return cfg


def snap(cfg):
    out = T10.snap(cfg)
    out["__curriculum__"] = dict(cfg.curriculum.slew_dec.params)
    out["__adr__"] = T10.adr_of(cfg)
    out["__sr__"] = list(cfg.sr_calls)
    out["__bank__"] = dict(cfg.events.reset_pose_bank.params)
    return out


def test_gene(S9, S10, S11, G10, G11, mdp):
    print("5. the gene")
    ref = stub_cfg(mdp)
    G10.study_s10(ref, **G11.PARENT["levers"])
    cfg = stub_cfg(mdp)
    G11.study_s11(cfg)
    before = snap(ref)
    check(snap(cfg) == before, "study_s11() = study_s10 at s10_t90's eight values BIT FOR BIT (every reward term, the slew curriculum, the "
                               "ADR, the sr call, the bank)")
    check(list(inspect.signature(G11.study_s11).parameters)[1:] == list(G11.P0)
          and all(inspect.signature(G11.study_s11).parameters[k].default == v for k, v in G11.P0.items()) and set(G11.P0) == set(G11.RANGE)
          and all(G11.RANGE[k][0] <= v <= G11.RANGE[k][1] for k, v in G11.P0.items()),
          f"study_s11's keywords = P0's levers in order, each default = P0, inside RANGE: {G11.P0}")
    p = AIL / "milestone_checkpoints" / G11.PARENT["milestone"] / "overrides.json"
    if p.exists():
        line = json.loads(p.read_text())["edit_raw"][0]
        got = {k: float(v) for k, v in re.findall(r"(\w+)=(-?[\d.]+)", line.split("study_s10(self,", 1)[1])}
        ok = got == G11.PARENT["levers"] and (p.parent / f"model_{G11.PARENT['it']}.pt").exists()
        check(ok, f"PARENT = {G11.PARENT['milestone']}/overrides.json's study_s10 line + model_{G11.PARENT['it']}.pt")
    else:
        print(f"  (skip) {p} not beside this checkout")

    def changed(**kw):
        c = stub_cfg(mdp)
        G11.study_s11(c, **kw)
        now = snap(c)
        return c, {k: now[k] for k in set(now) | set(before) if now.get(k) != before.get(k)}

    c, ch = changed(stop_dec=0.5 + 5e-7, com_hold_w=-0.009, capture_w=0.009, stance_nominal=0.004, force_cap_x=1.004, land_speed_w=-0.009)
    check(not ch, "below the off thresholds (stop_dec within 1e-6 of 0.5, |w| < 0.01, blend < 0.005, x < 1.005): the parent")
    s0, nr = G11.ramp_ticks()
    c, ch = changed(stop_dec=3.0)
    check(set(ch) == {"__curriculum__"} and ch["__curriculum__"] == dict(command_name="base_velocity", dec_from=(0.5, 0.5, 1.0), dec_to=(3.0, 3.0, 6.0),
                                                                          start_step=s0, ramp_steps=nr)
          and s0 == (204944 + 300) * 24 and nr == 24000,
          f"stop_dec 3: only the slew curriculum: (0.5, 0.5, 1) -> (3, 3, 6) over ticks {s0} -> {s0 + nr} (it 205244 -> 206244)")
    c, ch = changed(com_hold_w=-60.0)
    check(set(ch) == {G11.TERM_HOLD} and ch[G11.TERM_HOLD] == (S11.com_hold_stop, -60.0, {"x0": 0.005, "allow": 0.035, "cap": 0.10}),
          f"com_hold_w -60: only + rewards.{G11.TERM_HOLD}")
    c, ch = changed(capture_w=10.0)
    check(set(ch) == {G11.TERM_CAPTURE} and ch[G11.TERM_CAPTURE] == (S11.capture_step, 10.0, {"x0": 0.005, "allow": 0.035, "cap": 0.10}),
          f"capture_w 10: only + rewards.{G11.TERM_CAPTURE}")
    c, ch = changed(stance_nominal=0.7)
    t = ch.get("feet_width_hold_standing")
    check(set(ch) == {"feet_width_hold_standing"} and t[0] is S11.feet_width_hold_blend and t[1] == 3.0
          and t[2] == {**before["feet_width_hold_standing"][2], "target": 0.32, "blend": 0.7},
          "stance_nominal 0.7: only feet_width_hold_standing -> the blend anchor (target 0.32, blend 0.7), the parent's weight and std")
    c, ch = changed(force_cap_x=3.0)
    t = ch.get("feet_force_cap")
    check(set(ch) == {"feet_force_cap"} and t[0] is S9.contact_forces_slow and abs(t[1] - 3.0 * -0.0162) < 1e-12
          and t[2] == before["feet_force_cap"][2], f"force_cap_x 3: only feet_force_cap's weight -0.0162 -> {t[1]:.4f}")
    c, ch = changed(land_speed_w=-0.5)
    check(set(ch) == {G11.TERM_TD} and ch[G11.TERM_TD] == (S11.touchdown_speed, -0.5, {"vz_cap": 2.0}),
          f"land_speed_w -0.5: only + rewards.{G11.TERM_TD}")
    c, ch = changed(energy_slow=0.6)
    t = ch.get("energy")
    check(set(ch) == {"energy"} and t[0] is before["energy"][0] and t[1] == before["energy"][1]
          and t[2] == {**before["energy"][2], "slow_scale": 0.6} and G11.P0["energy_slow"] == G11.PARENT["levers"]["energy_slow"],
          f"energy_slow 0.6 (the parent {G11.PARENT['levers']['energy_slow']}): only rewards.energy's slow_scale (s10's own mechanism)")
    c, ch = changed(stop_dec=5.0, com_hold_w=-100.0, capture_w=20.0, stance_nominal=1.0, force_cap_x=4.0, land_speed_w=-1.0, energy_slow=1.0)
    check(set(ch) == {"__curriculum__", G11.TERM_HOLD, G11.TERM_CAPTURE, "feet_width_hold_standing", "feet_force_cap", G11.TERM_TD, "energy"},
          f"every lever at its top: exactly the seven changes {sorted(ch)}")
    out_of_range = [dict(stop_dec=0.4), dict(stop_dec=5.1), dict(com_hold_w=1.0), dict(capture_w=-1.0), dict(stance_nominal=1.1),
                    dict(force_cap_x=0.9), dict(force_cap_x=4.1), dict(land_speed_w=0.5), dict(land_speed_w=-1.1), dict(energy_slow=0.29),
                    dict(energy_slow=1.01)]
    check(all(refused(G11.study_s11, stub_cfg(mdp), **kw) for kw in out_of_range), "out-of-range values refused (11 cases)")
    bad = stub_cfg(mdp)
    bad.curriculum.slew_dec.params["dec_to"] = (0.7, 0.7, 1.4)
    bad2 = stub_cfg(mdp)
    bad2.rewards.feet_force_cap.weight = -0.03
    bad3 = stub_cfg(mdp)
    bad3.rewards.feet_width_hold_standing.weight = 2.0
    bad4 = stub_cfg(mdp)
    G10.study_s10(bad4, **G11.PARENT["levers"])
    check(refused(G11.study_s11, bad, stop_dec=2.0) and refused(G11.study_s11, bad2, force_cap_x=2.0) and refused(G11.study_s11, bad3, stance_nominal=1.0)
          and refused(G11.gene_com_hold, bad4, -1.0) is False and refused(G11.gene_com_hold, bad4, -1.0),
          "a non-parent slew ramp / feet_force_cap / width hold underneath refused; a second com_hold term refused")
    for k, v in (("com_hold_w", -1.0), ("capture_w", 1.0), ("land_speed_w", -1.0), ("stance_nominal", 0.5)):
        c = stub_cfg(mdp)
        G11.study_s11(c, **{k: v})
        t = [x for x in vars(c.rewards).values() if x.func in (S11.com_hold_stop, S11.capture_step, S11.touchdown_speed, S11.feet_width_hold_blend)]
        sig = inspect.signature(t[0].func).parameters
        check(len(t) == 1 and all(p in sig for p in t[0].params), f"{k}: every param of {t[0].func.__name__} is an argument of it")


# ── 6. the slew ramp through the real slew_dec_ramp ─────────────────────────────────────────────────────────────────────────────────
def real_slew_dec_ramp():
    """lm7j.slew_dec_ramp compiled alone from its source (lm7j imports the simulator), with a stub SlewVelocityCommand"""
    src = (PKG / "mdp/lm7j.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "slew_dec_ramp")
    code = compile(ast.Module(body=[fn], type_ignores=[]), "lm7j.slew_dec_ramp", "exec")

    class SlewVelocityCommand:
        def __init__(self):
            self.dec = None

        def set_dec(self, dec):
            self.dec = tuple(dec)

    ns = {"torch": torch, "SlewVelocityCommand": SlewVelocityCommand}
    exec(code, ns)
    return ns["slew_dec_ramp"], SlewVelocityCommand


def test_ramp(G11, mdp):
    print("6. the slew ramp the stop_dec gene writes (the real slew_dec_ramp)")
    ramp, Cmd = real_slew_dec_ramp()
    c = stub_cfg(mdp)
    G11.study_s11(c, stop_dec=3.0)
    prm = dict(c.curriculum.slew_dec.params)
    term = Cmd()
    env = SimpleNamespace(common_step_counter=0, device="cpu", command_manager=SimpleNamespace(get_term=lambda name: term))
    vals = {}
    s0, nr = G11.ramp_ticks()
    for name, tick in (("resume", 204944 * 24), ("warm-up end", s0), ("half", s0 + nr // 2), ("end", s0 + nr), ("later", s0 + 10 * nr)):
        env.common_step_counter = tick
        ramp(env, None, **prm)
        vals[name] = term.dec
    check(vals["resume"] == (0.5, 0.5, 1.0) and vals["warm-up end"] == (0.5, 0.5, 1.0), f"at the resume tick and through the warm-up: {vals['resume']} (the parent)")
    check(all(abs(a - b) < 1e-9 for a, b in zip(vals["half"], (1.75, 1.75, 3.5))), f"halfway: {vals['half']}")
    check(vals["end"] == (3.0, 3.0, 6.0) and vals["later"] == (3.0, 3.0, 6.0), f"at the end and after: {vals['end']} (wz at 2d)")


def main():
    torch.set_default_dtype(torch.float32)
    S9, S10, S11, G10, G11, mdp = load()
    test_com_hold(S11)
    test_capture(S11)
    test_touchdown_speed(S11)
    test_width(S11)
    test_gene(S9, S10, S11, G10, G11, mdp)
    test_ramp(G11, mdp)
    print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAIL(S):\n  " + "\n  ".join(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
