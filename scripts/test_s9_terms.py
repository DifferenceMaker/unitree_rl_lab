"""study s9 terms and gene, unit tests (no simulator, 2026-12-10): the REAL mdp/s9.py, mdp/lm7i.py and robots/h1_2/s9_env_cfg.py imported
through a stub package (isaaclab stubbed; the four parent terms s9 multiplies -- action_rate_l2, contact_forces, energy_cmd_gated,
joint_torque_over_limit, feet_width_walking -- are plain stand-ins: s9 calls them, it never re-writes them). Checks:
  1. window_steps (0.5 s = 25 steps, 0.375 s = 19, 0.75 s = 38, below two steps = 1).
  2. step_mean against a brute-force mean over each env's own episode samples (random data, random resets), one push per env step however
     many terms ask, a NaN sample reads as 0.
  3. the planar kernel: a one-step window = lm7i.track_lin_vel_xy_split BIT FOR BIT; standing under a 0.10 m/s command earns what the
     parent pays (0.16); stepping at the commanded mean with a 0.089 m/s rms sway earns ~1 where the parent's kernel pays ~0.4 on
     average; a shuffle at half the speed earns 0.64; a command change with perfect tracking carries no error.
  4. the yaw terms: one shared ring (one push per step for three terms), L1 = |mean e|, L2 = (mean e)^2, the kernel = lm7i's at a
     one-step window bit for bit; standing under a turn command = the parent's price.
  5. the slow band g(c) and the five scaled terms: scale 1 = the parent's term bit for bit; x scale inside the band; x1 at a stand and
     from 0.40 up; feet_width_walking_slow only where a sideways speed is commanded.
  6. the gene on a stub cfg: study_s9() passes sr_env_cfg.study_s8_sr exactly the keywords of the parent's overrides.json line (the
     literal below; compared with the milestone's file when aspired-isaac-lab is beside this checkout) and sets its handover bank; at the
     defaults no reward term changes; each lever swaps exactly its terms; the off thresholds; adr_wmax -> the quantile rule + w_max;
     out-of-range values refused.
Usage: python -I scripts/test_s9_terms.py   (any python with torch)   -> "ALL PASS"
"""
import importlib
import json
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion"
OVERRIDES = REPO.parent / "aspired-isaac-lab/milestone_checkpoints/sr1_stick_hist_adr_2026-12-08/overrides.json"
PARENT_LINE = ('study_s8_sr(self, walk_nominal_y=0.1107, width_target=0.317, width_std=0.0505, near_walk=0.24, lin_cref=0.1099, '
               'ang_cref=0.0878, lin_l1_w=-1.1708, pose_legs_w=2.5747, torso_dev_w=-1.8805, stance_anchor="hold", dr_gain=0.8636, '
               'dr_fric=0.07, dr_delay=0.3521, dr_com=0.5693, dr_enc_ankle=0.55, dr_misc=0.7825, stop_place_w=46.0521, '
               'feet_step_price_w=-3.4692, vy_roll_w=-0.9802, yaw_l1_w=-35.0771, stand_roll_w=-0.5, enc_ap_top=0.0323, enc_floor=0.0232, '
               'stick=True, stick_centre="pair_mean", history_length=5, adr=True, adr_groups=("stick",))')
PARENT_BANK = "balance_p16c_sw_enc01_2026-10-22_ff_2026-12-08.pt"
FAILS = []
DT = 0.02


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


# ── the stub package ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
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


def load():
    for k in [k for k in sys.modules if k.startswith(("unitree_rl_lab", "isaaclab"))]:
        del sys.modules[k]
    m = {n: types.ModuleType(n) for n in ("isaaclab", "isaaclab.envs", "isaaclab.envs.mdp", "isaaclab.managers", "isaaclab.utils",
                                          "isaaclab.utils.math")}
    m["isaaclab.managers"].SceneEntityCfg = lambda name, **kw: SimpleNamespace(name=name, **kw)
    m["isaaclab.envs.mdp"].action_rate_l2 = base_action_rate
    m["isaaclab.envs.mdp"].contact_forces = base_contact_forces
    m["isaaclab.utils.math"].yaw_quat = lambda q: q                       # the tests keep the base level and unrotated: the yaw frame
    m["isaaclab.utils.math"].quat_apply_inverse = lambda q, v: v         # is the world frame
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

    def study_s8_sr(cfg, **kw):
        cfg.sr_calls.append(dict(kw))
    sr.study_s8_sr = study_s8_sr
    sys.modules[sr.__name__] = sr
    imp = importlib.import_module
    L7I = imp("unitree_rl_lab.tasks.locomotion.mdp.lm7i")
    S9 = imp("unitree_rl_lab.tasks.locomotion.mdp.s9")
    # the mdp namespace the gene reads: the parent's functions by the names the real mdp/__init__ exports
    mdp.track_lin_vel_xy_split, mdp.track_ang_vel_z_exp_rel = L7I.track_lin_vel_xy_split, L7I.track_ang_vel_z_exp_rel
    mdp.track_yaw_err_l2 = lambda env, command_name="base_velocity": None
    mdp.track_yaw_err_l1 = lambda env, command_name="base_velocity": None
    mdp.action_rate_l2, mdp.contact_forces = base_action_rate, base_contact_forces
    mdp.energy_cmd_gated, mdp.joint_torque_over_limit, mdp.feet_width_walking = base_energy, base_torque, base_width
    mdp.s9 = S9
    G = imp("unitree_rl_lab.tasks.locomotion.robots.h1_2.s9_env_cfg")
    return L7I, S9, G, mdp


def make_env(n: int):
    data = SimpleNamespace(root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1), root_lin_vel_w=torch.zeros(n, 3),
                           root_ang_vel_b=torch.zeros(n, 3))
    env = SimpleNamespace(step_dt=DT, common_step_counter=0, episode_length_buf=torch.zeros(n, dtype=torch.long), num_envs=n,
                          scene={"robot": SimpleNamespace(data=data)}, cmd=torch.zeros(n, 3), base={})
    env.command_manager = SimpleNamespace(get_command=lambda name: env.cmd)
    return env, data


def tick(env, reset=None):
    """one env step up to the reward call: Isaac Lab increments both counters, computes the rewards, THEN resets (episode_length_buf 0)"""
    env.common_step_counter += 1
    env.episode_length_buf += 1
    if reset is not None:                                    # the envs reset at the END of the previous step
        env.episode_length_buf[reset] = 1


ROBOT = SimpleNamespace(name="robot")


# ── 1 / 2. the window ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_window(S9):
    print("1. window_steps")
    w = {s: S9.window_steps(s, DT) for s in (0.5, 0.375, 0.75, 0.8, 0.03, 0.02, 0.0)}
    check(w == {0.5: 25, 0.375: 19, 0.75: 38, 0.8: 40, 0.03: 2, 0.02: 1, 0.0: 1},
          f"0.5 s = 25 env steps, 0.375 s (one step of the 0.75 s gait) = 19, 0.75 s (one stride) = 38, 0.8 s = 40, 0.03 s = 2, below = 1: {w}")
    print("2. step_mean")
    n, S, T = 16, 7, 220
    env, _ = make_env(n)
    g = torch.Generator().manual_seed(4)
    hist = [[] for _ in range(n)]                            # each env's samples of its CURRENT episode
    worst, pushes_ok = 0.0, True
    pending = None
    for t in range(T):
        tick(env, pending)
        if pending is not None:
            for i in pending.tolist():
                hist[i] = []
        v = torch.randn(n, 2, generator=g)
        for i in range(n):
            hist[i].append(v[i].clone())
        m1 = S9.step_mean(env, "t", v, S * DT)
        st = env._s9_win[f"t:{S}"]
        n1 = st["n"].clone()
        m2 = S9.step_mean(env, "t", torch.full_like(v, 99.0), S * DT)      # a second term in the same env step: no push, the same mean
        pushes_ok &= bool(torch.equal(st["n"], n1)) and m2 is m1
        want = torch.stack([torch.stack(h[-S:]).mean(dim=0) for h in hist])
        worst = max(worst, float((m1 - want).abs().max()))
        pending = torch.nonzero(torch.rand(n, generator=g) < 0.04).flatten()
        pending = pending if pending.numel() else None
    check(worst < 1e-6, f"{T} steps x {n} envs, window {S} steps, random resets: the mean = the brute-force mean of the env's own last "
                        f"{S} samples of its episode (max diff {worst:.1e}); no sample crosses a reset")
    check(pushes_ok, "a second call in the same env step returns the same tensor and pushes nothing (terms share one ring)")
    env, _ = make_env(2)
    tick(env)
    m = S9.step_mean(env, "nan", torch.tensor([[float("nan")], [2.0]]), 0.1)
    check(torch.equal(m, torch.tensor([[0.0], [2.0]])), "a NaN sample reads as 0 (the ring never holds a NaN)")


# ── 3. the planar kernel ───────────────────────────────────────────────────────────────────────────────────────────────────────────
KW = dict(std=0.0817, std_stand=0.5, command_name="base_velocity", cmd_thr=0.03, asset_cfg=ROBOT, cref=0.1099, fmin=0.25)


def test_lin(L7I, S9):
    print("3. track_lin_vel_xy_split_mean")
    n = 512
    env, d = make_env(n)
    g = torch.Generator().manual_seed(1)
    same = True
    for _ in range(20):
        tick(env)
        env.cmd = torch.randn(n, 3, generator=g) * 0.15
        env.cmd[:64] = 0.0                                    # standing rows
        env.cmd[64:128, 1:] = 0.0                             # pure slow forward / backward rows
        d.root_lin_vel_w[:] = torch.randn(n, 3, generator=g) * 0.1
        same &= bool(torch.equal(S9.track_lin_vel_xy_split_mean(env, window_s=0.02, **KW), L7I.track_lin_vel_xy_split(env, **KW)))
    check(same, "a one-step window = lm7i.track_lin_vel_xy_split BIT FOR BIT (20 steps x 512 envs: standing, narrowed and wide rows)")
    sig = 0.0817 * 0.10 / 0.1099
    env, d = make_env(4)                                      # env 0 stands, 1 steps at the commanded mean, 2 shuffles at half speed, 3 follows a command change
    par = []
    for k in range(200):
        tick(env)
        t = k * DT
        env.cmd = torch.tensor([[0.10, 0, 0], [0.10, 0, 0], [0.10, 0, 0], [0.40 if k < 100 else 0.10, 0, 0]])
        sway = 0.089 * math.sqrt(2.0) * math.sin(2 * math.pi * t / 0.5)
        d.root_lin_vel_w[:] = torch.tensor([[0, 0, 0], [0.10 + sway, 0, 0], [0.05 + sway, 0, 0], [0.40 if k < 100 else 0.10, 0, 0]])
        r = S9.track_lin_vel_xy_split_mean(env, window_s=0.5, **KW)
        p = L7I.track_lin_vel_xy_split(env, **KW)
        if k >= 50:
            par.append(p.clone())
        if k == 105:
            r_change = float(r[3])
    par = torch.stack(par).mean(dim=0)
    stand = math.exp(-(0.10 / sig) ** 2)
    check(abs(float(r[0]) - stand) < 1e-5 and abs(float(par[0]) - stand) < 1e-5,
          f"standing under a 0.10 m/s command: {float(r[0]):.3f} = the parent's {float(par[0]):.3f} = exp(-(0.10 / {sig:.4f})^2) (no gift to standing)")
    check(float(r[1]) > 0.99 and 0.3 < float(par[1]) < 0.55,
          f"stepping at the commanded mean with a 0.089 m/s rms sway (period 0.5 s): {float(r[1]):.3f} of the term; the parent's per-step "
          f"kernel pays {float(par[1]):.3f} on average for the same walk")
    half = math.exp(-(0.05 / sig) ** 2)
    check(abs(float(r[2]) - half) < 0.01, f"a shuffle at half the commanded speed: {float(r[2]):.3f} = exp(-(0.05 / {sig:.4f})^2) = {half:.3f} "
                                          "(a wrong mean is still priced)")
    check(r_change > 0.999, f"0.40 -> 0.10 m/s with the speed following: {r_change:.4f} five steps after the change (the window holds errors, "
                            "not speeds: nothing is carried over from the old command)")


# ── 4. the yaw terms ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_yaw(L7I, S9):
    print("4. the yaw terms")
    kw = dict(std=0.0817, command_name="base_velocity", asset_cfg=ROBOT, cref=0.0878, fmin=0.25)
    n = 256
    env, d = make_env(n)
    g = torch.Generator().manual_seed(2)
    same = True
    for _ in range(20):
        tick(env)
        env.cmd = torch.randn(n, 3, generator=g) * 0.1
        env.cmd[:32] = 0.0
        d.root_ang_vel_b[:] = torch.randn(n, 3, generator=g) * 0.1
        e = env.cmd[:, 2] - d.root_ang_vel_b[:, 2]
        same &= bool(torch.equal(S9.track_ang_vel_z_exp_rel_mean(env, window_s=0.02, **kw), L7I.track_ang_vel_z_exp_rel(env, **kw)))
        same &= bool(torch.equal(S9.track_yaw_err_l2_mean(env, window_s=0.02), torch.square(e)))
        same &= bool(torch.equal(S9.track_yaw_err_l1_mean(env, window_s=0.02), torch.abs(e)))
    check(same, "a one-step window = lm7i.track_ang_vel_z_exp_rel, (wz_cmd - wz)^2 and |wz_cmd - wz| BIT FOR BIT (20 steps x 256 envs)")
    env, d = make_env(2)                                      # env 0 stands under a 0.10 rad/s turn command, env 1 turns at the mean with a sway
    one_ring = True
    for k in range(150):
        tick(env)
        env.cmd = torch.tensor([[0, 0, 0.10], [0, 0, 0.10]])
        d.root_ang_vel_b[:, 2] = torch.tensor([0.0, 0.10 + 0.12 * math.sin(2 * math.pi * k * DT / 0.5)])
        a = S9.track_ang_vel_z_exp_rel_mean(env, window_s=0.5, **kw)
        n_after_first = env._s9_win["yaw:25"]["n"].clone()
        l2 = S9.track_yaw_err_l2_mean(env, window_s=0.5)
        l1 = S9.track_yaw_err_l1_mean(env, window_s=0.5)
        one_ring &= len([k_ for k_ in env._s9_win if k_.startswith("yaw")]) == 1 and bool(torch.equal(env._s9_win["yaw:25"]["n"], n_after_first))
    check(one_ring, "the three yaw terms share ONE ring: one push per env step")
    check(abs(float(l1[0]) - 0.10) < 1e-6 and abs(float(l2[0]) - 0.01) < 1e-6 and abs(float(a[0]) - math.exp(-(0.10 / 0.0817) ** 2)) < 1e-5,
          f"standing under a 0.10 rad/s turn command: L1 {float(l1[0]):.3f}, L2 {float(l2[0]):.4f}, kernel {float(a[0]):.3f} = the parent's prices")
    check(float(l1[1]) < 2e-3 and float(l2[1]) < 1e-5 and float(a[1]) > 0.999,
          f"turning at the commanded mean with a +-0.12 rad/s sway: L1 {float(l1[1]):.4f}, L2 {float(l2[1]):.6f}, kernel {float(a[1]):.4f} "
          "(per step the parent charges the L1 0.076 and the L2 0.0072 on average)")


# ── 5. the slow band ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_slow(S9):
    print("5. the slow band and the scaled terms")
    c = [0.0, 0.029, 0.03, 0.10, 0.25, 0.325, 0.40, 1.0]
    env, _ = make_env(len(c) + 1)
    env.cmd = torch.tensor([[x, 0, 0] for x in c] + [[0.06, 0.0, 0.08]])
    gband = S9.slow_band(env)
    want = torch.tensor([0, 0, 1, 1, 1, 0.5, 0, 0, 1.0])
    check(torch.allclose(gband, want, atol=1e-6), f"g(c) at |c| = {c} + a mixed (vx 0.06, wz 0.08): {[round(float(x), 3) for x in gband]}")
    f = S9.slow_factor(env, 0.5)
    check(torch.allclose(f, 1 - 0.5 * want, atol=1e-6), f"the factor at scale 0.5: {[round(float(x), 3) for x in f]} (x1 at a stand and from 0.40)")
    n = env.num_envs
    g = torch.Generator().manual_seed(3)
    env.base = {k: torch.rand(n, generator=g) + 0.1 for k in ("action_rate", "contact", "energy", "torque", "width")}
    sc, ac = SimpleNamespace(name="contact_forces"), ROBOT
    calls = {
        "action_rate_l2_slow": (lambda s: S9.action_rate_l2_slow(env, slow_scale=s), base_action_rate(env)),
        "energy_cmd_gated_slow": (lambda s: S9.energy_cmd_gated_slow(env, slow_scale=s, command_name="base_velocity", moving_scale=0.5, cmd_ref=0.1, asset_cfg=ac),
                                  base_energy(env, "base_velocity", 0.5, 0.1, ac)),
        "contact_forces_slow": (lambda s: S9.contact_forces_slow(env, threshold=1000.0, sensor_cfg=sc, slow_scale=s), base_contact_forces(env, 1000.0, sc)),
        "joint_torque_over_limit_slow": (lambda s: S9.joint_torque_over_limit_slow(env, slow_scale=s, limit_nm=100.0, asset_cfg=ac), base_torque(env, 100.0, ac)),
    }
    for name, (fn, base) in calls.items():
        check(torch.equal(fn(1.0), base) and torch.allclose(fn(0.5), base * f, atol=1e-7) and torch.allclose(fn(0.0), base * (1 - want), atol=1e-7),
              f"{name}: scale 1 = the parent's term bit for bit; scale 0.5 / 0 = the term x the factor")
    env.cmd = torch.tensor([[0.10, 0, 0], [0, 0.10, 0], [0, -0.10, 0], [0, 0, 0.10], [0.10, 0.02, 0], [0, 0.5, 0], [0, 0, 0], [0.3, 0.1, 0], [0, 0.03, 0]])
    w = lambda s: S9.feet_width_walking_slow(env, asset_cfg=ac, slow_scale=s, target=0.317, std=0.0505)   # noqa: E731
    base = base_width(env, ac, 0.317, 0.0505, "base_velocity", 0.03)
    cn = torch.linalg.norm(env.cmd, dim=1)
    exp_f = torch.tensor([1, 0.2, 0.2, 1, 1, 1, 1, 1 - 0.8 * float((0.40 - cn[7]) / 0.15), 0.2])
    check(torch.equal(w(1.0), base) and torch.allclose(w(0.2), base * exp_f, atol=1e-6),
          "feet_width_walking_slow: scale 1 = the parent's term bit for bit; x scale only for a slow command WITH a sideways part (forward 0.10, a "
          "turn, vy 0.02 below the gate and vy 0.5: x1)")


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
    return SimpleNamespace(rewards=R, events=ev, sim=SimpleNamespace(dt=0.005), decimation=4, sr_calls=[])


def snap(cfg):
    return {k: (t.func, t.weight, dict(t.params)) for k, t in vars(cfg.rewards).items()}


def test_gene(S9, G, mdp):
    print("6. the gene")
    got = {}
    eval(PARENT_LINE, {"study_s8_sr": lambda cfg, **kw: got.update(kw), "self": None})
    check(got == {**G.T41, **G.SR1}, "the gene's T41 + SR1 keywords = the parent's edit line (the literal in this file), key for key")
    if OVERRIDES.is_file():
        ov = json.loads(OVERRIDES.read_text())
        check(ov["edit_raw"][0].endswith("." + PARENT_LINE) and ov["edit_raw"][1].split('"')[-2] == PARENT_BANK == G.BANK
              and ov["milestone"] == G.S9_PARENT["milestone"],
              "that literal and the bank = milestone_checkpoints/sr1_stick_hist_adr_2026-12-08/overrides.json's two edit lines")
    else:
        print(f"  --   {OVERRIDES} not beside this checkout: the literal is not compared with the milestone's file here")
    cfg = stub_cfg(mdp)
    before = snap(cfg)
    G.study_s9(cfg)
    check(cfg.sr_calls == [{**G.T41, **G.SR1}] and snap(cfg) == before and cfg.events.reset_pose_bank.params["bank"] == PARENT_BANK,
          "study_s9(): ONE study_s8_sr call with exactly the parent's keywords (no adr_rule, no adr_w_max), the parent's bank, no reward term touched")
    cfg = stub_cfg(mdp)
    G.study_s9(cfg, lin_win_s=0.029, yaw_win_s=0.0, adr_wmax=0.004)
    check(snap(cfg) == before and cfg.sr_calls == [{**G.T41, **G.SR1}], "a window below 0.03 s and adr_wmax below 0.005 = the parent (off)")

    def changed(**lv):
        cfg = stub_cfg(mdp)
        G.study_s9(cfg, **lv)
        now = snap(cfg)
        return cfg, {k: now[k] for k in now if now[k] != before[k]}
    cfg, ch = changed(lin_win_s=0.5)
    check(set(ch) == {"track_lin_vel_xy"} and ch["track_lin_vel_xy"][0] is S9.track_lin_vel_xy_split_mean
          and ch["track_lin_vel_xy"][2] == {**before["track_lin_vel_xy"][2], "window_s": 0.5} and ch["track_lin_vel_xy"][1] == 8.3361,
          "lin_win_s 0.5: only track_lin_vel_xy changes -- the mean kernel, the parent's params + window_s 0.5, the parent's weight")
    cfg, ch = changed(yaw_win_s=0.375)
    fn = {"track_ang_vel_z": S9.track_ang_vel_z_exp_rel_mean, "track_yaw": S9.track_yaw_err_l2_mean, "track_yaw_l1": S9.track_yaw_err_l1_mean}
    check(set(ch) == set(fn) and all(ch[k][0] is f and ch[k][2] == {**before[k][2], "window_s": 0.375} and ch[k][1] == before[k][1] for k, f in fn.items()),
          "yaw_win_s 0.375: only the three yaw terms change, one window, the parent's params and weights")
    for lever, terms in (("rate_slow", {"action_rate": S9.action_rate_l2_slow}), ("energy_slow", {"energy": S9.energy_cmd_gated_slow}),
                         ("caps_slow", {"feet_force_cap": S9.contact_forces_slow, "knee_torque_cap": S9.joint_torque_over_limit_slow}),
                         ("width_slow", {"feet_width_walking": S9.feet_width_walking_slow})):
        cfg, ch = changed(**{lever: 0.5})
        check(set(ch) == set(terms) and all(ch[k][0] is f and ch[k][1] == before[k][1]
                                            and ch[k][2] == {"command_name": "base_velocity", **before[k][2], "slow_scale": 0.5} for k, f in terms.items()),
              f"{lever} 0.5: only {sorted(terms)} change -- the scaled term, the parent's params + slow_scale 0.5, the parent's weight")
    cfg, ch = changed(adr_wmax=0.5)
    check(not ch and cfg.sr_calls == [{**G.T41, **G.SR1, "adr_rule": "quantile", "adr_w_max": 0.5}],
          "adr_wmax 0.5: no reward term changes; study_s8_sr gets adr_rule 'quantile' and adr_w_max 0.5 on top of the parent's keywords")
    bad = dict(lin_win_s=0.81, yaw_win_s=-0.1, rate_slow=0.29, energy_slow=1.01, caps_slow=0.2, width_slow=-0.01, adr_wmax=1.2)
    check(all(refused(G.study_s9, stub_cfg(mdp), **{k: v}) for k, v in bad.items()), f"refused, one at a time: {bad}")
    cfg = stub_cfg(mdp)
    cfg.rewards.action_rate.weight = -0.5
    check(refused(G.study_s9, cfg, rate_slow=0.5), "refused: a lever on a term that is not the parent's underneath (action_rate at -0.5)")
    import inspect
    ok = True
    for f in (S9.track_lin_vel_xy_split_mean, S9.track_ang_vel_z_exp_rel_mean, S9.track_yaw_err_l2_mean, S9.track_yaw_err_l1_mean,
              S9.action_rate_l2_slow, S9.energy_cmd_gated_slow, S9.contact_forces_slow, S9.joint_torque_over_limit_slow, S9.feet_width_walking_slow):
        ok &= list(inspect.signature(f).parameters)[0] == "env"
    cfg = stub_cfg(mdp)
    G.study_s9(cfg, lin_win_s=0.5, yaw_win_s=0.5, rate_slow=0.5, energy_slow=0.5, caps_slow=0.5, width_slow=0.5)
    for k, t in vars(cfg.rewards).items():                   # the reward manager's own check: every param is an argument of the term
        ok &= set(t.params) <= set(list(inspect.signature(t.func).parameters)[1:])
    check(ok, "every lever on at once: each term's params are arguments of its function (the reward manager's check)")


def main():
    torch.set_default_dtype(torch.float32)
    L7I, S9, G, mdp = load()
    test_window(S9)
    test_lin(L7I, S9)
    test_yaw(L7I, S9)
    test_slow(S9)
    test_gene(S9, G, mdp)
    print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAIL(S):\n  " + "\n  ".join(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
