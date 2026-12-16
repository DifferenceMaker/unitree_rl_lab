"""study s10 terms and gene, unit tests (no simulator, 2026-12-14): the REAL mdp/s10.py, mdp/s9.py, mdp/lm7i.py, robots/h1_2/s9_env_cfg.py
and robots/h1_2/s10_env_cfg.py imported through a stub package (isaaclab stubbed, the parent terms s9 multiplies are plain stand-ins, as in
test_s9_terms.py). A stub scene drives the stance state step by step: a command, a base tilt (gravity vector), each foot's air clock and
last air time (as Isaac Lab's ContactSensor keeps them), the base / feet / CoM velocities. Checks:
  1. the stance state: the per-foot clock since the last REAL touchdown (air >= 0.10 s), running in the air too -- a flicker does not
     restart it, a reset counts as a settled stance; the stance weight w = clip((s - 0.375) / 0.375, 0, 1); a real swing = air in
     [0.10, 0.60] s; the quiet-stand reference (EMA over zero-command settled steps, frozen under a command); a landing between two env
     steps judged by the sensor's last air time.
  2. stepping_reward: = max(1 - w, a real swing) x g_slow on a slow linear command: 0 standing and leaning, 1 from 0.10 s after the
     first lift-off on through the walk, 1 - w in a pause, 0.50 s for a foot held up then 0; 0 for a flicker, at a zero command (marching
     in place), for a normal-speed and for a turn-only command.
  3. lean_before_step: = (rise - 1 deg) x w x g_slow on both-feet-down steps; 0 at a zero command (however tilted), 0 with a foot in
     the air, 0 in the walk (w = 0), 0 for a normal-speed or a turn-only command, 0 within the allowance.
  4. the blend kernel: blend 0 = s9.track_lin_vel_xy_split_mean BIT FOR BIT (and = lm7i at a one-step window); blend 1 on the feet:
     a lean (base moving at the command, feet still) earns what standing earns, a walk with the feet advancing earns ~1; blend 1 on the
     CoM pays the lean like the base does (the measurement's verdict); standing rows untouched; the base ring is not disturbed.
  5. resets: an episode's first reward call sets the clocks to a settled stance and the reference to the reset pose; no NaN at a
     standstill, with zero vectors or with NaN injected.
  6. the gene: study_s10() = study_s9 at the parent's seven values bit for bit (the sr call, the bank, every reward term, the ADR event's
     settings); each lever touches only its terms; the off thresholds; out-of-range and non-parent terms refused; a contact sensor without
     air time refused; every term's params are arguments of its function; P0's re-opened s9 centres (the step costs + yaw_win_s +
     adr_wmax) = the parent's; FROZEN + REOPENED = s9's seven levers; yaw_win_s (confirmed 2026-12-16) = study_s9 at the lever's value bit
     for bit, touching only the three yaw-tracking terms (0 / below 0.03 s = the per-step terms, 0.10 = a 5-step window); adr_wmax (new
     2026-12-16) = study_s9 at the lever's value bit for bit, touching no reward term, only the ADR (>= 0.005: the quantile rule up to w =
     the lever; below: the rho rule with w_max PINNED to 0); the candidates' levers = their milestones' overrides.json (when beside this
     checkout, read only).
  7. the warm-start restore (mdp/adr_state.py, the real AdrState, torch only): the parent's checkpoint ADR state (stick w 0.2771; read from
     the milestone when beside this checkout) loaded under the settings the gene writes: the centre keeps 0.2771, 0.15 restores as 0.15,
     0 / 0.004 as 0 (the pin); the same load under study_s9 at adr_wmax 0 (no pin) keeps 0.2771 = the trap the pin closes; the band
     bounds at the restored width = centre x (1 -+ (0.10 + 0.40 w)).
Usage: python -I scripts/test_s10_terms.py   (any python with torch)   -> "ALL PASS"
"""
import importlib
import importlib.util
import inspect
import json
import math
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion"
AIL = REPO.parent / "aspired-isaac-lab"
FAILS = []
DT = 0.02
ROBOT = SimpleNamespace(name="robot")
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
ROBOT_BODIES = ["pelvis", "a", "b", "c", "d", "left_ankle_roll_link", "e", "f", "g", "right_ankle_roll_link", "h", "i"]   # feet at 5, 9
SENSOR_BODIES = ["right_ankle_roll_link", "x", "left_ankle_roll_link"]                                                    # feet at 2, 0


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


# ── the stub package (test_s9_terms.py's, + RewardTermCfg) ────────────────────────────────────────────────────────────────────────
def base_action_rate(env):
    return env.base["action_rate"]


def base_contact_forces(env, threshold, sensor_cfg):
    return env.base["contact"] * (threshold / 1000.0)


def base_energy(env, command_name, moving_scale, cmd_ref, asset_cfg):
    return env.base["energy"] * moving_scale


def base_torque(env, limit_nm, asset_cfg):
    return env.base["torque"] * (limit_nm / 100.0)


def base_width(env, asset_cfg, target, std, command_name, cmd_thr):
    return env.base["width"] * (torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) >= cmd_thr).float()


def load_adr_ranges():
    """robots/h1_2/adr_ranges.py by its path (pure python: the ADR settings and pass-rule entries the gene writes into events.adr)"""
    spec = importlib.util.spec_from_file_location("adr_ranges_by_path", PKG / "robots/h1_2/adr_ranges.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load():
    for k in [k for k in sys.modules if k.startswith(("unitree_rl_lab", "isaaclab"))]:
        del sys.modules[k]
    m = {n: types.ModuleType(n) for n in ("isaaclab", "isaaclab.envs", "isaaclab.envs.mdp", "isaaclab.managers", "isaaclab.utils",
                                          "isaaclab.utils.math")}
    m["isaaclab.managers"].SceneEntityCfg = lambda name, **kw: SimpleNamespace(name=name, **kw)
    m["isaaclab.managers"].RewardTermCfg = lambda func, weight, params=None: SimpleNamespace(func=func, weight=weight, params=dict(params or {}))
    m["isaaclab.envs.mdp"].action_rate_l2 = base_action_rate
    m["isaaclab.envs.mdp"].contact_forces = base_contact_forces
    m["isaaclab.utils.math"].yaw_quat = lambda q: q                       # the base stays level and unrotated: yaw frame = world frame
    m["isaaclab.utils.math"].quat_apply_inverse = lambda q, v: v
    sys.modules.update(m)
    names = ("unitree_rl_lab", "unitree_rl_lab.tasks", "unitree_rl_lab.tasks.locomotion", "unitree_rl_lab.tasks.locomotion.mdp",
             "unitree_rl_lab.tasks.locomotion.robots", "unitree_rl_lab.tasks.locomotion.robots.h1_2")
    pk = {n: types.ModuleType(n) for n in names}
    for n in names:
        pk[n].__path__ = []
    mdp = pk["unitree_rl_lab.tasks.locomotion.mdp"]
    mdp.__path__ = [str(PKG / "mdp")]
    pk["unitree_rl_lab.tasks.locomotion.robots.h1_2"].__path__ = [str(PKG / "robots/h1_2")]
    pk["unitree_rl_lab.tasks.locomotion"].mdp = mdp
    sys.modules.update(pk)
    for mod, fns in (("lm7j", {"feet_width_walking": base_width}), ("lm7u", {"energy_cmd_gated": base_energy}),
                     ("rewards", {"joint_torque_over_limit": base_torque})):
        s = types.ModuleType(f"{mdp.__name__}.{mod}")
        for k, f in fns.items():
            setattr(s, k, f)
        sys.modules[s.__name__] = s
    sr = types.ModuleType("unitree_rl_lab.tasks.locomotion.robots.h1_2.sr_env_cfg")
    RA = load_adr_ranges()

    def study_s8_sr(cfg, **kw):
        cfg.sr_calls.append(dict(kw))
        if kw.get("adr"):                       # events.adr's params as adr_env_cfg.study_s8_adr writes them (the real adr_ranges settings)
            st = {k: kw.get(f"adr_{k}", v) for k, v in RA.SETTINGS.items()}
            st.update(RA.rule_settings(kw.get("adr_rule", RA.RULE_SETTINGS["rule"])))
            groups = tuple(kw.get("adr_groups", RA.GROUPS))
            cfg.events.adr = SimpleNamespace(params={"groups": list(groups), "init": {g: st["w_min"] for g in groups}, "settings": st})
            if st.get("rule") == "quantile":
                cfg.events.adr_count = SimpleNamespace(params={"event_term_name": "adr"})
    sr.study_s8_sr = study_s8_sr
    sys.modules[sr.__name__] = sr
    imp = importlib.import_module
    L7I = imp("unitree_rl_lab.tasks.locomotion.mdp.lm7i")
    S9 = imp("unitree_rl_lab.tasks.locomotion.mdp.s9")
    S10 = imp("unitree_rl_lab.tasks.locomotion.mdp.s10")
    mdp.track_lin_vel_xy_split, mdp.track_ang_vel_z_exp_rel = L7I.track_lin_vel_xy_split, L7I.track_ang_vel_z_exp_rel
    mdp.track_yaw_err_l2 = lambda env, command_name="base_velocity": None
    mdp.track_yaw_err_l1 = lambda env, command_name="base_velocity": None
    mdp.action_rate_l2, mdp.contact_forces = base_action_rate, base_contact_forces
    mdp.energy_cmd_gated, mdp.joint_torque_over_limit, mdp.feet_width_walking = base_energy, base_torque, base_width
    mdp.s9, mdp.s10 = S9, S10
    G9 = imp("unitree_rl_lab.tasks.locomotion.robots.h1_2.s9_env_cfg")
    G10 = imp("unitree_rl_lab.tasks.locomotion.robots.h1_2.s10_env_cfg")
    return L7I, S9, S10, G9, G10, mdp


# ── the stub scene ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
class Scene(dict):
    pass


def finder(names):
    def find_bodies(want, preserve_order=False):
        ids = [names.index(w) for w in want]
        return ids, list(want)
    return find_bodies


def make_env(n: int):
    B = len(ROBOT_BODIES)
    data = SimpleNamespace(root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1), root_lin_vel_w=torch.zeros(n, 3),
                           root_ang_vel_b=torch.zeros(n, 3), projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1),
                           body_pos_w=torch.zeros(n, B, 3), body_lin_vel_w=torch.zeros(n, B, 3), body_com_pos_w=torch.zeros(n, B, 3),
                           body_com_lin_vel_w=torch.zeros(n, B, 3))
    m = torch.ones(n, B)
    robot = SimpleNamespace(data=data, find_bodies=finder(ROBOT_BODIES), root_physx_view=SimpleNamespace(get_masses=lambda: m.clone()))
    sensor = SimpleNamespace(data=SimpleNamespace(current_air_time=torch.zeros(n, len(SENSOR_BODIES)), last_air_time=torch.zeros(n, len(SENSOR_BODIES))),
                             find_bodies=finder(SENSOR_BODIES))
    scene = Scene(robot=robot)
    scene.sensors = {"contact_forces": sensor}
    env = SimpleNamespace(step_dt=DT, common_step_counter=0, episode_length_buf=torch.zeros(n, dtype=torch.long), num_envs=n, device="cpu",
                          scene=scene, cmd=torch.zeros(n, 3), base={})
    env.command_manager = SimpleNamespace(get_command=lambda name: env.cmd)
    return env, data, sensor


def tick(env, reset=None):
    """one env step up to the reward call: Isaac Lab increments both counters, computes the rewards, THEN resets (episode_length_buf 0)"""
    env.common_step_counter += 1
    env.episode_length_buf += 1
    if reset is not None:
        env.episode_length_buf[reset] = 1


def tilt(deg: float):
    r = math.radians(deg)
    return torch.tensor([math.sin(r), 0.0, -math.cos(r)])


class Walker:
    """per env: the foot air clocks (left, right) advanced by dt while a foot is up, the last air time written at the touchdown (Isaac
    Lab's ContactSensor); step(up) says which feet are up this step; a reset zeroes both (the sensor's reset)"""

    def __init__(self, sensor, n):
        self.sensor, self.n = sensor, n
        self.air = torch.zeros(n, 2)
        self.last = torch.zeros(n, 2)

    def reset(self, ids):
        self.air[ids] = 0.0
        self.last[ids] = 0.0

    def step(self, up):
        up = torch.as_tensor(up, dtype=torch.bool).reshape(self.n, 2)
        land = ~up & (self.air > 0)
        self.last = torch.where(land, self.air, self.last)
        self.air = torch.where(up, self.air + DT, torch.zeros_like(self.air))
        d = self.sensor.data
        d.current_air_time[:, 2], d.current_air_time[:, 0] = self.air[:, 0], self.air[:, 1]   # the sensor's body order: right at 0, left at 2
        d.last_air_time[:, 2], d.last_air_time[:, 0] = self.last[:, 0], self.last[:, 1]


KEYS = ("lean", "step", "w", "settled", "rise", "swing", "stepping", "down", "since")


def run(S10, n, steps, plan, reset_at=None):
    """plan(k) -> (cmd (n, 3), tilt deg (n,), feet up (n, 2) bool); returns per-step tensors of the two terms and the state's keys"""
    env, data, sensor = make_env(n)
    w = Walker(sensor, n)
    out = {k: [] for k in KEYS}
    for k in range(steps):
        rs = reset_at.get(k) if reset_at else None
        tick(env, rs)
        if rs is not None:
            w.reset(rs)
        cmd, deg, up = plan(k)
        env.cmd = torch.as_tensor(cmd, dtype=torch.float32).reshape(n, 3).clone()
        data.projected_gravity_b[:] = torch.stack([tilt(float(x)) for x in torch.as_tensor(deg, dtype=torch.float32).reshape(n)])
        w.step(up)
        out["lean"].append(S10.lean_before_step(env, allow=1.0).clone())
        out["step"].append(S10.stepping_reward(env).clone())
        st = S10.s10_state(env)
        for key in KEYS[2:]:
            out[key].append(st[key].clone())
    return {k: torch.stack(v) for k, v in out.items()}, env


def swing(k, k0, period=25, swing_len=15):
    """a walk from k0: steps of `period` env steps (0.5 s), each swing `swing_len` (0.30 s), the right foot first"""
    if k < k0:
        return (False, False)
    p = (k - k0) % (2 * period)
    return (period <= p < period + swing_len, p < swing_len)


# ── 1-3. the stance state, the stepping reward, the lean penalty ──────────────────────────────────────────────────────────────────
def test_stance(S10):
    print("1-3. the stance state, stepping_reward, lean_before_step")
    check(all(abs(float(S10.settle_weight(torch.tensor(s))) - v) < 1e-6 for s, v in ((0.0, 0.0), (0.375, 0.0), (0.5625, 0.5), (0.75, 1.0), (3.0, 1.0))),
          "settle_weight: 0 up to 0.375 s (one step), 0.5 at 0.5625 s, 1 from 0.75 s (one stride) on")
    # env 0: THE START FROM STANDSTILL. zero command 2 s (upright), vx -0.10 at k=100, leans 0 -> 3 deg over 1 s with both feet down,
    #        lifts the left foot at k=150 for 0.3 s (lands k=165), then walks (0.5 s steps, 0.3 s swings) at a held 3 deg tilt
    # env 1: zero command throughout, tilted 5 deg, marching in place (real swings): no reward, no penalty
    # env 2: vx +0.10 from k=100 leaning to 2 deg by k=120; a FLICKER of the left foot k=120-122 (0.06 s); the right foot's real lift
    #        at k=140 (0.3 s)
    # env 3: a normal-speed start (vx 0.6) with env 0's lean and steps: nothing
    # env 4: a turn-only command (wz 0.2) from k=100 with env 0's lean and steps: nothing
    # env 5: A PAUSE. vy 0.10 from the episode's start: the left foot's real swing k=50-64 (lands k=65), then both feet down until the
    #        right foot lifts at k=96 (0.62 s after that landing) for 0.2 s
    # env 6: A FOOT HELD UP: vx -0.10 from k=100, upright; the left foot lifted at k=150 and held up to the end
    # env 7: the reference: zero command, tilt 0 to k=20, then 2 deg held; vx 0.10 at k=120 with the tilt still 2 deg
    n, steps = 8, 260

    def plan(k):
        cmd = torch.zeros(n, 3)
        deg = torch.zeros(n)
        up = torch.zeros(n, 2, dtype=torch.bool)
        lean0 = min(3.0, 3.0 * max(0, k - 100) / 50)
        if k >= 100:
            cmd[0, 0], cmd[3, 0], cmd[4, 2], cmd[2, 0], cmd[6, 0] = -0.10, 0.6, 0.2, 0.10, -0.10
        deg[0] = deg[3] = deg[4] = lean0
        for e in (0, 3, 4):
            up[e, 0] = 150 <= k < 165
            if k >= 165:
                up[e] = torch.tensor(swing(k, 165))
        deg[1] = 5.0
        up[1] = torch.tensor(swing(k, 10))
        deg[2] = min(2.0, 2.0 * max(0, k - 100) / 20)
        up[2, 0] = 120 <= k < 123
        up[2, 1] = 140 <= k < 155
        cmd[5, 1] = 0.10
        up[5, 0] = 50 <= k < 65
        up[5, 1] = 96 <= k < 106
        up[6, 0] = k >= 150
        deg[7] = 0.0 if k < 20 else 2.0
        if k >= 120:
            cmd[7, 0] = 0.10
        return cmd, deg, up

    o, env = run(S10, n, steps, plan)
    lean, stp, w, rise = o["lean"], o["step"], o["w"], o["rise"]
    # the stance weight: an episode starts settled (w 1 from its first step); after the start's landing (k=165) 0 on every
    # both-feet-down step of the walk
    wd = w[165:, 0] * o["down"][165:, 0].float()
    check(float(w[:150, 0].min()) == 1.0 and float(wd.max()) < 1e-6,
          f"the stance weight: 1 from the episode's first step (a reset is a settled stance) to the lift-off, 0 on every both-feet-down step "
          f"of the walk after the landing (max {float(wd.max()):.3f})")
    # THE STEPPING REWARD at the worked start (env 0): 0 while standing and leaning (k < 154), 1 from 0.10 s after the lift-off (k 154:
    # air 0.10) through the swing, the landing and the walk; per start = the time from 0.10 s after the first lift-off to the rung's end
    first = int(torch.nonzero(stp[:, 0]).flatten()[0])
    check(float(stp[:154, 0].abs().max()) == 0.0 and first == 154 and float(stp[154:, 0].min()) == 1.0,
          f"stepping_reward at the start from standstill: 0 for the 2.0 s of standing and the 1.0 s of leaning, 1 from k {first} (0.10 s of "
          f"air) on, through the landing and the walk ({float(stp[154:, 0].sum()) * DT:.2f} s x weight; a lift 0.5 s earlier = + 0.5 x weight)")
    # the worked lean (env 0): k=125 tilt 1.5 deg -> rise 1.5 -> (1.5 - 1) x w 1 x g_slow 1 = 0.5 per step; lean_w -2 -> -1.0 /s
    check(abs(float(rise[125, 0]) - 1.5) < 1e-3 and abs(float(lean[125, 0]) - 0.5) < 1e-3,
          f"lean_before_step at a 1.5 deg rise, settled, vx -0.10: {float(lean[125, 0]):.4f} = (1.5 - 1) x w 1 x g_slow 1 (at lean_w -2: -1.0 /s)")
    check(float(lean[100:117, 0].abs().max()) == 0.0 and abs(float(lean[149, 0]) - 1.94) < 1e-3,
          f"within the 1 deg allowance (k 100-116): 0; at the last step before the lift-off (2.94 deg): {float(lean[149, 0]):.3f}")
    check(float(lean[150:, 0].abs().max()) == 0.0, "from the lift-off on (a foot up, then the walk at a held 3 deg tilt, w = 0): no penalty")
    check(float(lean[:, 1].abs().max()) == 0.0 and float(stp[:, 1].abs().max()) == 0.0,
          "a 5 deg tilt marching in place under a ZERO command: no penalty, no stepping reward on any step")
    check(float(lean[:, 3].abs().max()) == 0.0 and float(stp[:, 3].abs().max()) == 0.0, "a normal-speed start (0.6 m/s): slow band 0, nothing")
    check(float(lean[:, 4].abs().max()) == 0.0 and float(stp[:, 4].abs().max()) == 0.0, "a turn-only command: nothing")
    # the flicker (env 2): no clock restart, no reward for it; the penalty off while the foot is up, back after it; the real lift pays
    check(float(w[123:140, 2].min()) == 1.0 and float(stp[100:144, 2].abs().max()) == 0.0 and float(lean[120:123, 2].abs().max()) == 0.0
          and abs(float(lean[130, 2]) - 1.0) < 1e-3 and float(stp[144:155, 2].min()) == 1.0,
          f"a 0.06 s flicker: the stance weight stays 1, no stepping reward for it, no penalty while the foot is up, the penalty back after "
          f"it ({float(lean[130, 2]):.3f}); the real lift at k=140 pays from k=144")
    # the pause (env 5): the landing at k=65 restarts the left clock -> 1 up to 0.375 s, then 1 - w: k 95 = 0.60 s -> 0.4
    check(float(stp[54:84, 5].min()) == 1.0 and abs(float(stp[95, 5]) - 0.4) < 1e-4 and float(stp[100:106, 5].min()) == 1.0,
          f"a pause after a step: 1 through the swing and 0.375 s of standing, then 1 - w (0.60 s after the landing: {float(stp[95, 5]):.4f} = "
          f"1 - (0.60 - 0.375) / 0.375), 1 again in the next real swing")
    # a foot held up (env 6): a real swing pays while its air is 0.10-0.60 s (k 154-179), then nothing (the clocks run on: w = 1)
    nz = torch.nonzero(stp[:, 6]).flatten().tolist()
    check(nz == list(range(154, 180)) and float(lean[150:, 6].abs().max()) == 0.0,
          f"a foot held up: paid for its first 0.50 s as a swing (k {nz[0] if nz else None}-{nz[-1] if nz else None}), then 0; no penalty (a foot up)")
    # the reference (env 7): the EMA follows the 2 deg stand over k 20-119 (100 steps at a = 1 - e^-0.02), frozen under the command:
    # rise at k 125 ~ 2 x (1 - a)^100 (small-angle), within the allowance -> no penalty
    a = 1.0 - math.exp(-DT / 1.0)
    want = 2.0 * (1.0 - a) ** 100
    check(abs(float(rise[125, 7]) - want) < 0.02 and abs(float(rise[200, 7]) - float(rise[125, 7])) < 1e-5 and float(lean[:, 7].abs().max()) == 0.0,
          f"the stand reference: an EMA over zero-command settled steps (rise at k 125 {float(rise[125, 7]):.3f} vs {want:.3f} deg), frozen under "
          f"the command (k 200 the same), a 2 deg stand tilt is not a lean")
    check(all(bool(torch.isfinite(o[k]).all()) for k in ("lean", "step", "rise", "w")) and float(stp.max()) <= 1.0 and float(stp.min()) >= 0.0,
          "every value finite; the stepping reward in [0, 1]")


def test_touchdown_inside_step(S10):
    print("1b. a landing between two env steps: the sensor's last air time decides whether it was a real step")
    env, data, sensor = make_env(2)
    ws = []
    for k in range(60):
        tick(env)
        env.cmd = torch.tensor([[0.10, 0.0, 0.0]] * 2)
        a = sensor.data
        for e, last in ((0, 0.10), (1, 0.06)):
            if 20 <= k < 24:                                    # left foot up 4 steps: air 0.02 .. 0.08 (never read >= 0.10)
                a.current_air_time[e, 2] = 0.02 * (k - 19)
            elif k == 24:                                       # landed inside this env step after `last` s in the air
                a.current_air_time[e, 2] = 0.0
                a.last_air_time[e, 2] = last
            else:
                a.current_air_time[e, 2] = 0.0
        S10.stepping_reward(env)
        ws.append(S10.s10_state(env)["w"].clone())
    ws = torch.stack(ws)
    check(float(ws[24, 0]) == 0.0 and float(ws[24, 1]) == 1.0 and float(ws[50, 0]) < 1.0,
          "last air 0.10 s: a real touchdown (the clock restarts: w 0, still < 1 0.52 s later); last air 0.06 s: a flicker (w stays 1)")


def test_reset(S10):
    print("5. resets and NaN")
    # env 0: walking under vx 0.10 (tilt 0) until the episode resets at k=60 into a standing pose tilted 3 deg (the sensor zeroed too),
    #        then stands under the same command
    # env 1: the same walk, the same 3 deg tilt and stand from k=60, without the reset (control)
    n = 2

    def plan(k):
        cmd = torch.zeros(n, 3)
        cmd[:, 0] = 0.10
        deg = torch.full((n,), 0.0 if k < 60 else 3.0)
        up = torch.zeros(n, 2, dtype=torch.bool)
        if k < 60:
            up[:] = torch.tensor(swing(k, 10))
        return cmd, deg, up
    o, env = run(S10, n, 120, plan, reset_at={60: torch.tensor([0])})
    check(float(o["w"][59, 0]) < 1e-6 and float(o["step"][59, 0]) == 1.0 and float(o["w"][60, 0]) == 1.0 and float(o["step"][60, 0]) == 0.0,
          "a reset ends the walk's state: w 0 / stepping 1 the step before, a settled stance (w 1, stepping 0) at the reset step")
    check(float(o["rise"][60, 0]) < 1e-3 and float(o["lean"][60:, 0].abs().max()) == 0.0 and abs(float(o["lean"][110, 1]) - 2.0) < 1e-3,
          f"the reference restarts at the reset pose's gravity (rise {float(o['rise'][60, 0]):.1e} deg): no penalty after the reset; the control "
          f"env without the reset pays (3 - 1) x w 1 = {float(o['lean'][110, 1]):.3f} once settled")
    # NaN and zero vectors at a standstill
    env, data, sensor = make_env(3)
    ok = True
    for k in range(60):
        tick(env)
        env.cmd = torch.tensor([[0.10, 0, 0], [0.0, 0, 0], [0.10, 0, 0]])
        data.projected_gravity_b[:] = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [float("nan"), 0.0, -1.0]])
        sensor.data.current_air_time[2, 0] = float("nan") if k == 30 else 0.0
        sensor.data.last_air_time[2, 0] = float("nan") if k == 31 else 0.0
        for f in (S10.lean_before_step(env), S10.stepping_reward(env)):
            ok &= bool(torch.isfinite(f).all())
    check(ok, "no NaN at a standstill, with a zero gravity vector or with NaN injected into the gravity and the air times")


# ── 4. the blend kernel ────────────────────────────────────────────────────────────────────────────────────────────────────────────
KW = dict(std=0.0817, std_stand=0.5, command_name="base_velocity", cmd_thr=0.03, asset_cfg=ROBOT, cref=0.1099, fmin=0.25)


def test_blend(L7I, S9, S10):
    print("4. track_lin_vel_xy_split_mean_blend")
    n = 256
    ea, da, _ = make_env(n)
    eb, db, _ = make_env(n)
    ec, dc, _ = make_env(n)
    g = torch.Generator().manual_seed(7)
    same0, same1, ring_ok = True, True, True
    for _ in range(60):
        cmd = torch.randn(n, 3, generator=g) * 0.15
        cmd[:32] = 0.0
        v = torch.randn(n, 3, generator=g) * 0.1
        fv = torch.randn(n, len(ROBOT_BODIES), 3, generator=g) * 0.2
        for e, d in ((ea, da), (eb, db), (ec, dc)):
            tick(e)
            e.cmd = cmd.clone()
            d.root_lin_vel_w[:] = v
            d.body_lin_vel_w[:] = fv
        ra = S9.track_lin_vel_xy_split_mean(ea, window_s=0.5, **KW)
        rb = S10.track_lin_vel_xy_split_mean_blend(eb, window_s=0.5, blend=0.0, **KW)
        rc = S10.track_lin_vel_xy_split_mean_blend(ec, window_s=0.5, blend=0.7, **KW)
        same0 &= bool(torch.equal(ra, rb))
        same1 &= bool(torch.equal(S10.track_lin_vel_xy_split_mean_blend(eb, window_s=0.02, blend=0.0, **KW), L7I.track_lin_vel_xy_split(eb, **KW)))
        ring_ok &= bool(torch.equal(ea._s9_win["lin:25"]["buf"], ec._s9_win["lin:25"]["buf"]))
        st = torch.linalg.norm(cmd, dim=1) < 0.03
        ring_ok &= bool(torch.equal(rc[st], ra[st]))
    check(same0, "blend 0 = s9.track_lin_vel_xy_split_mean BIT FOR BIT (60 steps x 256 envs, window 0.5 s, standing + narrowed + wide rows)")
    check(same1, "blend 0 at a one-step window = lm7i.track_lin_vel_xy_split BIT FOR BIT")
    check(ring_ok, "blend 0.7: the base ring holds the same samples as the parent's; standing rows earn exactly the parent's value")
    # the lean vs the walk on the feet: env 0 leans (base at the command, feet still), env 1 walks (feet advance at the command on average:
    # one foot at 2 v for half a stride, the other still, alternating), env 2 stands still under the command
    env, d, _ = make_env(3)
    sig = 0.0817 * 0.10 / 0.1099
    stand = math.exp(-(0.10 / sig) ** 2)
    for k in range(120):
        tick(env)
        env.cmd = torch.tensor([[0.10, 0, 0]] * 3)
        d.root_lin_vel_w[:] = torch.tensor([[0.10, 0, 0], [0.10, 0, 0], [0, 0, 0]])
        half = (k // 19) % 2
        d.body_lin_vel_w[:] = 0.0
        d.body_lin_vel_w[1, 5 if half == 0 else 9, 0] = 0.20
        r_feet = S10.track_lin_vel_xy_split_mean_blend(env, window_s=0.5, blend=1.0, source="feet", src_window_s=0.76, **KW)
        r_base = S10.track_lin_vel_xy_split_mean_blend(env, window_s=0.5, blend=0.0, **KW)
    check(abs(float(r_feet[0]) - stand) < 1e-5 and float(r_base[0]) > 0.999,
          f"a lean (base at 0.10 m/s, feet still): the base kernel pays {float(r_base[0]):.3f}, blend 1 on the feet pays {float(r_feet[0]):.3f} "
          f"= standing's exp(-(0.10 / {sig:.4f})^2) = {stand:.3f}")
    check(float(r_feet[1]) > 0.999 and abs(float(r_feet[2]) - stand) < 1e-5,
          f"a walk whose feet advance at the command over a stride (0.76 s window): {float(r_feet[1]):.4f}; standing still: {float(r_feet[2]):.3f}")
    env, d, _ = make_env(1)
    for k in range(40):
        tick(env)
        env.cmd = torch.tensor([[0.10, 0, 0]])
        d.root_lin_vel_w[:] = torch.tensor([[0.10, 0, 0]])
        d.body_com_lin_vel_w[:] = torch.tensor([0.09, 0, 0])                # the lean's CoM: ~90 % of the base's speed (measured)
        r_com = S10.track_lin_vel_xy_split_mean_blend(env, window_s=0.5, blend=1.0, source="com", src_window_s=0.5, **KW)
    want = math.exp(-(0.01 / sig) ** 2)
    check(abs(float(r_com[0]) - want) < 1e-4, f"blend 1 on the CoM pays a lean whose CoM moves at 90 % of the command {float(r_com[0]):.3f} "
                                             f"(= exp(-(0.01 / {sig:.4f})^2)): the CoM source does not remove the incentive")
    check(refused_value(lambda: S10.source_velocity_w(env, "knees")), "an unknown blend source is refused")


def refused_value(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


# ── 6. the gene ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def stub_cfg(mdp):
    T = lambda func, weight, **params: SimpleNamespace(func=func, weight=weight, params=dict(params))   # noqa: E731
    R = SimpleNamespace(
        track_lin_vel_xy=T(mdp.track_lin_vel_xy_split, 8.3361, std=0.15, std_stand=0.5, command_name="base_velocity", cmd_thr=0.03, cref=0.1099, fmin=0.25),
        track_ang_vel_z=T(mdp.track_ang_vel_z_exp_rel, 14.0, command_name="base_velocity", std=0.15, cref=0.0878, fmin=0.25),
        track_yaw=T(mdp.track_yaw_err_l2, -30.7727, command_name="base_velocity"),
        track_yaw_l1=T(mdp.track_yaw_err_l1, -35.0771, command_name="base_velocity"),
        action_rate=T(mdp.action_rate_l2, -0.647),
        energy=T(mdp.energy_cmd_gated, -0.01, command_name="base_velocity", moving_scale=0.5, cmd_ref=0.1, asset_cfg="robot"),
        feet_force_cap=T(mdp.contact_forces, -0.0162, threshold=1000.0, sensor_cfg="feet"),
        knee_torque_cap=T(mdp.joint_torque_over_limit, -0.2, limit_nm=100.0, asset_cfg="knees"),
        feet_width_walking=T(mdp.feet_width_walking, 1.5, asset_cfg="feet", target=0.317, std=0.0505, command_name="base_velocity", cmd_thr=0.03))
    ev = SimpleNamespace(reset_pose_bank=SimpleNamespace(params={"bank": "the_trunk_bank.pt", "prob": 0.5, "pos_noise": 0.03, "vel_noise": 0.3, "hold_s": 3.0}))
    return SimpleNamespace(rewards=R, events=ev, sim=SimpleNamespace(dt=0.005), decimation=4, sr_calls=[],
                           scene=SimpleNamespace(contact_forces=SimpleNamespace(track_air_time=True)))


def snap(cfg):
    return {k: (t.func, t.weight, dict(t.params)) for k, t in vars(cfg.rewards).items()}


def adr_of(cfg):
    """the ADR as the stub's study_s8_sr wrote it (events.adr settings / init, whether the quantile rule's count event exists)"""
    e = getattr(cfg.events, "adr", None)
    return None if e is None else dict(settings=dict(e.params["settings"]), init=dict(e.params["init"]), count=hasattr(cfg.events, "adr_count"))


def test_gene(S9, S10, G9, G10, mdp):
    print("6. the gene")
    lv = G10.PARENT["levers"]
    ref = stub_cfg(mdp)
    G9.study_s9(ref, **lv)
    cfg = stub_cfg(mdp)
    G10.study_s10(cfg)
    check(snap(cfg) == snap(ref) and cfg.sr_calls == ref.sr_calls and cfg.events.reset_pose_bank.params == ref.events.reset_pose_bank.params
          and adr_of(cfg) == adr_of(ref) and adr_of(ref) is not None,
          f"study_s10() = study_s9 at the parent {G10.S10_PARENT}'s seven values BIT FOR BIT: the sr call, the bank, every reward term, the "
          f"ADR event (rule {adr_of(ref)['settings'].get('rule')}, w_max {adr_of(ref)['settings']['w_max']})")
    check(all(G10.P0[k] == lv[k] for k in G10.REOPENED) and set(G10.P0) == set(G10.RANGE)
          and set(G10.FROZEN) | set(G10.REOPENED) == set(lv) and not set(G10.FROZEN) & set(G10.REOPENED)
          and {"yaw_win_s", "adr_wmax"} <= set(G10.REOPENED) and set(G10.FROZEN) == {"lin_win_s", "width_slow"},
          f"P0's re-opened s9 centres = the parent's ({', '.join(f'{k} {lv[k]}' for k in G10.REOPENED)}); FROZEN {G10.FROZEN} + REOPENED = s9's "
          f"seven levers; P0 and RANGE name the same levers")
    check(list(inspect.signature(G10.study_s10).parameters)[1:] == list(G10.P0)
          and all(inspect.signature(G10.study_s10).parameters[k].default == v for k, v in G10.P0.items()),
          f"study_s10's keywords = P0's levers in order, each default = P0: {list(G10.P0)}")
    cfg = stub_cfg(mdp)
    G10.study_s10(cfg, step_w=0.009, lean_w=-0.009, support_blend=0.004)
    check(snap(cfg) == snap(ref), "step_w / lean_w below 0.01 and support_blend below 0.005 = the parent (off)")
    before = snap(ref)
    adr0 = adr_of(ref)

    def changed(**kw):
        """the reward terms that differ from the parent's, + "__adr__" when the ADR event's settings / init / count event differ"""
        c = stub_cfg(mdp)
        G10.study_s10(c, **kw)
        now = snap(c)
        out = {k: now[k] for k in now if now.get(k) != before.get(k)}
        if adr_of(c) != adr0:
            out["__adr__"] = adr_of(c)
        return c, out
    c, ch = changed(step_w=2.0)
    check(set(ch) == {G10.TERM_STEP} and ch[G10.TERM_STEP] == (S10.stepping_reward, 2.0, {}),
          f"step_w 2: only + rewards.{G10.TERM_STEP} (stepping_reward, weight 2)")
    c, ch = changed(lean_w=-0.5)
    check(set(ch) == {G10.TERM_LEAN} and ch[G10.TERM_LEAN] == (S10.lean_before_step, -0.5, {"allow": 1.0}),
          f"lean_w -0.5: only + rewards.{G10.TERM_LEAN} (lean_before_step, weight -0.5, allowance 1 deg)")
    c, ch = changed(support_blend=0.6)
    t = ch.get("track_lin_vel_xy")
    check(set(ch) == {"track_lin_vel_xy"} and t[0] is S10.track_lin_vel_xy_split_mean_blend and t[1] == 8.3361
          and t[2] == {**before["track_lin_vel_xy"][2], "blend": 0.6, "source": "feet", "src_window_s": 0.75},
          "support_blend 0.6: only track_lin_vel_xy changes -- the blend kernel, the parent's params (its window) + blend 0.6 on the feet "
          "over 0.75 s, the parent's weight")
    for lever, terms in (("rate_slow", ("action_rate",)), ("energy_slow", ("energy",)), ("caps_slow", ("feet_force_cap", "knee_torque_cap"))):
        c, ch = changed(**{lever: 0.5})
        check(set(ch) == set(terms) and all(ch[k][0] is before[k][0] and ch[k][1] == before[k][1]
                                            and ch[k][2] == {**before[k][2], "slow_scale": 0.5} for k in terms),
              f"{lever} 0.5 (parent {lv[lever]}): only {list(terms)} change -- their slow_scale, nothing else")
    # yaw_win_s (confirmed 2026-12-16): s9's yaw window re-applied at the lever's value, nothing else touched
    yaw_terms = ("track_ang_vel_z", "track_yaw", "track_yaw_l1")
    plain = snap(stub_cfg(mdp))                               # the sr1 parent's per-step yaw terms, before any s9 window
    steps = {v: S9.window_steps(v, DT) for v in (lv["yaw_win_s"], 0.10)}
    check(steps == {lv["yaw_win_s"]: 2, 0.10: 5}, f"yaw_win_s in env steps of {DT} s: the parent's {lv['yaw_win_s']} = 2, the top 0.10 = 5 ({steps})")
    for v in (0.0, 0.02, 0.10):
        c, ch = changed(yaw_win_s=v)
        r9 = stub_cfg(mdp)
        G9.study_s9(r9, **{**lv, "yaw_win_s": v})
        same9 = snap(c) == snap(r9) and c.sr_calls == r9.sr_calls
        if v < G9.WIN_OFF_S:
            want = all(ch[k] == plain[k] for k in yaw_terms)
            what = "the per-step yaw terms of the sr1 parent (no window)"
        else:
            want = all(ch[k][0] is before[k][0] and ch[k][1] == before[k][1] and ch[k][2] == {**before[k][2], "window_s": v} for k in yaw_terms)
            what = f"the parent's s9 mean terms with window_s {v:g} ({S9.window_steps(v, DT)} steps)"
        check(same9 and set(ch) == set(yaw_terms) and want,
              f"yaw_win_s {v:g} (parent {lv['yaw_win_s']}): = study_s9 at that value bit for bit; only {list(yaw_terms)} change -- {what}")
    # adr_wmax (new 2026-12-16): s9's world lever re-applied at the lever's value; no reward term touched; below 0.005 the rho rule with
    # w_max PINNED to 0 (gene_adr_off: the warm-start trap of part B)
    check(adr0["settings"].get("rule") == "quantile" and adr0["settings"]["w_max"] == lv["adr_wmax"] and adr0["count"] and adr0["init"] == {"stick": 0.0},
          f"the parent's ADR: the quantile rule up to w {lv['adr_wmax']} (events.adr_count present), from w 0")
    for v in (0.0, 0.004, 0.15, 0.28):
        c, ch = changed(adr_wmax=v)
        r9 = stub_cfg(mdp)
        G9.study_s9(r9, **{**lv, "adr_wmax": v})
        a, a9 = adr_of(c), adr_of(r9)
        same9 = snap(c) == snap(r9) and c.sr_calls == r9.sr_calls
        if v < G9.ADR_OFF:
            want = (a9["settings"]["w_max"] == 1.0 and "rule" not in a9["settings"] and not a9["count"]
                    and a == {**a9, "settings": {**a9["settings"], "w_max": 0.0}})
            what = "the sr1 parent's ADR (rho rule, no count event) with w_max PINNED 1 -> 0 (study_s9 alone leaves w_max 1)"
        else:
            want = a == a9 and a["settings"]["w_max"] == v and a["settings"].get("rule") == "quantile" and a["count"]
            what = f"the quantile rule up to w {v:g} (= study_s9 at {v:g} bit for bit)"
        check(same9 and set(ch) == {"__adr__"} and want,
              f"adr_wmax {v:g} (parent {lv['adr_wmax']}): no reward term changes, the sr call = study_s9's at that value; the ADR = {what}")
    c = stub_cfg(mdp)
    G9.study_s9(c, **lv)
    check(refused(G10.gene_adr_off, c), "refused: gene_adr_off on an ADR that is not the sr1 parent's (the quantile rule underneath)")
    check(abs(G10.adr_half(0.0) - 0.10) < 1e-12 and abs(G10.adr_half(lv["adr_wmax"]) - 0.21084) < 1e-9 and abs(G10.adr_half(1.0) - 0.50) < 1e-12,
          f"the stick band's half-width 0.10 + 0.40 w: w 0 -> 0.10, the parent's {lv['adr_wmax']} -> {G10.adr_half(lv['adr_wmax']):.5f}, w 1 -> 0.50")
    bad = dict(step_w=4.1, lean_w=0.1, support_blend=1.01, rate_slow=0.29, energy_slow=-0.01, caps_slow=0.2, yaw_win_s=0.11, adr_wmax=0.29)
    check(refused(G10.study_s10, stub_cfg(mdp), lean_w=-5.1) and refused(G10.study_s10, stub_cfg(mdp), yaw_win_s=-0.01)
          and refused(G10.study_s10, stub_cfg(mdp), adr_wmax=-0.01),
          "refused: lean_w -5.1, yaw_win_s -0.01, adr_wmax -0.01 (below the range)")
    check(all(refused(G10.study_s10, stub_cfg(mdp), **{k: v}) for k, v in bad.items()), f"refused, one at a time: {bad}")
    c = stub_cfg(mdp)
    c.rewards.track_lin_vel_xy.weight = 8.0
    check(refused(G10.study_s10, c, support_blend=0.5), "refused: support_blend on a tracking term that is not the parent's (weight 8.0)")
    for kw in (dict(step_w=1.0), dict(lean_w=-1.0)):
        c = stub_cfg(mdp)
        c.scene.contact_forces.track_air_time = False
        check(refused(G10.study_s10, c, **kw), f"refused: {kw} on a contact sensor that does not track air time")
    c = stub_cfg(mdp)
    c.rewards.s10_stepping = SimpleNamespace(func=None, weight=1.0, params={})
    check(refused(G10.study_s10, c, step_w=1.0), "refused: a stepping term already underneath")
    ok = True
    c = stub_cfg(mdp)
    G10.study_s10(c, step_w=2.0, lean_w=-1.0, support_blend=0.5, rate_slow=0.5, energy_slow=0.5, caps_slow=0.5, yaw_win_s=0.08, adr_wmax=0.1)
    for k, t in vars(c.rewards).items():                     # the reward manager's own check: every param is an argument of the term
        ok &= set(t.params) <= set(list(inspect.signature(t.func).parameters)[1:]) and list(inspect.signature(t.func).parameters)[0] == "env"
    check(ok and len(vars(c.rewards)) == len(before) + 2 and adr_of(c)["settings"]["w_max"] == 0.1,
          "every lever on at once: two terms added, every term's params are arguments of its function, the ADR up to w 0.1")
    # each candidate: a valid study_s9 call, P0 switchable
    for name, cand in G10.S9_CANDIDATES.items():
        c = stub_cfg(mdp)
        G9.study_s9(c, **cand["levers"])
    check(True, f"each s9 candidate's seven values build through study_s9: {sorted(G10.S9_CANDIDATES)}")
    hits = 0
    for name, cand in G10.S9_CANDIDATES.items():
        p = AIL / "milestone_checkpoints" / cand["milestone"] / "overrides.json"
        if not p.is_file():
            continue
        line = " ".join(json.loads(p.read_text())["edit_raw"])
        got = {k: float(v) for k, v in re.findall(r"(\w+)=([-\d.e]+)", re.search(r"study_s9\(self(.*?)\)", line).group(1))}
        ok = got == cand["levers"] and any(f.name == f"model_{cand['it']}.pt" for f in p.parent.iterdir())
        check(ok, f"{name}: the levers and model_{cand['it']}.pt = {cand['milestone']}/overrides.json + its checkpoint")
        hits += 1
    if not hits:
        print(f"  --   {AIL} not beside this checkout: the candidates are not compared with their milestones here")


# ── 7. the warm-start restore of the ADR state under the gene's settings ──────────────────────────────────────────────────────────
def parent_adr_state(G10):
    """the parent's checkpoint infos['adr'] (read only, when the milestone is beside this checkout), else the same state built here"""
    p = AIL / "milestone_checkpoints" / G10.PARENT["milestone"] / f"model_{G10.PARENT['it']}.pt"
    if p.is_file():
        return torch.load(p, map_location="cpu", weights_only=False)["infos"]["adr"], f"{p.parent.name}/{p.name}"
    return None, None


def test_restore(G9, G10, mdp):
    print("7. the warm-start restore (mdp/adr_state.py AdrState.load_state_dict) under the settings the gene writes")
    spec = importlib.util.spec_from_file_location("adr_state_by_path", PKG / "mdp/adr_state.py")
    AS = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(AS)
    table = {"stick": {"j": [0.9, 1.1, 0.5, 1.5]}}          # one joint, centre 1: lo0 hi0 = x0.90 x1.10, lo1 hi1 = x0.50 x1.50
    w0 = G10.PARENT["levers"]["adr_wmax"]
    saved, src = parent_adr_state(G10)
    if saved is None:                                        # the parent's state as its run saved it: quantile rule, w_max = w = 0.2771
        a = AS.AdrState(("stick",), table, 4, "cpu", rule="quantile", w_max=w0, init={"stick": w0})
        saved, src = a.state_dict(), "built here (the milestone is not beside this checkout)"
    check(abs(saved["w"]["stick"] - w0) < 1e-9 and saved["settings"].get("rule") == "quantile",
          f"the parent's saved ADR state ({src}): stick w {saved['w']['stick']}, rule {saved['settings'].get('rule')}, w_max {saved['settings']['w_max']}")

    def restored(c):
        p = c.events.adr.params
        a = AS.AdrState(p["groups"], table, 4, "cpu", init=p["init"], **p["settings"])
        msg = a.load_state_dict(saved)
        lo, hi = a.bounds("stick")
        return a.w["stick"], float(lo[0]), float(hi[0]), msg
    for v, want in ((w0, w0), (0.15, 0.15), (0.004, 0.0), (0.0, 0.0)):
        c = stub_cfg(mdp)
        G10.study_s10(c, adr_wmax=v)
        w, lo, hi, msg = restored(c)
        h = G10.adr_half(want)
        check(abs(w - want) < 1e-9 and abs(lo - (1 - h)) < 1e-6 and abs(hi - (1 + h)) < 1e-6,
              f"study_s10(adr_wmax={v:g}): the restored width {w:g} (want {want:g}), band x{lo:.4f} .. x{hi:.4f} = 1 -+ (0.10 + 0.40 x {want:g}) "
              f"| {msg.split(';')[0]}")
    r9 = stub_cfg(mdp)
    G9.study_s9(r9, **{**G10.PARENT["levers"], "adr_wmax": 0.0})
    w, lo, hi, _ = restored(r9)
    check(abs(w - w0) < 1e-9, f"THE TRAP without the pin: study_s9 at adr_wmax 0 (rho rule, w_max 1) restores {w:g} = x{lo:.4f} .. x{hi:.4f}, "
                              f"not the sr1 parent's x0.90 .. x1.10")


def main():
    torch.set_default_dtype(torch.float32)
    L7I, S9, S10, G9, G10, mdp = load()
    test_stance(S10)
    test_touchdown_inside_step(S10)
    test_blend(L7I, S9, S10)
    test_reset(S10)
    test_gene(S9, S10, G9, G10, mdp)
    test_restore(G9, G10, mdp)
    print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAIL(S):\n  " + "\n  ".join(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
