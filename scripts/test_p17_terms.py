"""p17 tests without the simulator (2026-12-14): robots/h1_2/p17_env_cfg.py, mdp/p17.py, the critic transplant
(logs/p17_scaffold_2026-12-14/pad_critic_keep_adam.py) with utils/history_warmstart.py. Isaac Lab is stubbed (its managers' cfg
classes as plain records); mdp/curriculums.py (episode_boundary_due), mdp/adr_state.py (AdrState), utils/history_warmstart.py and
rsl_rl (MLPModel, PPO.load) are the REAL code.
  1. the rung tables: main ladder 0.010 -> ENC_TOP in 8 rungs, the high ladder + 3 rungs to 1.5 x ENC_TOP, per-rung factor <= x1.252.
  2. the genes on a stub cfg: every option off = study_bal1 only; each option changes exactly its own fields; options compose.
  3. the ladder gate (encoder_offset_ladder_still): partial episodes skipped, nothing before hold_until, the rung-0 reference = Q05,
     promote / hold on survival and on the stillness pass share, one decision per boundary, ref_min defers, resume restarts.
  4. the bank event's arm command (reset_from_pose_bank_arm): the picked envs' command = their arm joints, the others untouched.
  5. ADR's joint three-quality rule (AdrStateMulti, adr_gate_still, adr_count_all; 5th scope update 2026-12-14): (a) the walk's path
     unchanged: mdp/adr.py, adr_state.py, adr_ranges.py, adr_env_cfg.py == HEAD (git diff 0 lines), HEAD's AdrState gives the same
     decisions / state / log on a walk-like stream (rules quantile and rho), nothing patched, AdrState refuses quantile_multi; (b) nominal
     pass ~ 0.95 (independent and correlated qualities), unchanged edges WIDEN, three separate 5 % cuts would pass ~0.857; (c) each
     quality ALONE made worse on the edges drops their pass (0.5 sd: theory 0.916; 2 sd: SHRINK) with that quality as the worst rank;
     direction of the velocity rank; checkpoint round trip; a weight change clears the ring.
  6. warm start on the REAL bal1_t29 checkpoint + its padded transplant through maybe_load_with_history and rsl_rl PPO.load:
     actor 87 -> 435 / 870 (float64 parent-action gap < 1e-9), critic 130 = the parent's on any offsets, Adam state loads and steps;
     the unpadded parent into a 130 critic is refused (why the transplant exists).
Usage: /home/aspired-comp-2/miniconda3/envs/isaacsim/bin/python -I scripts/test_p17_terms.py  -> "ALL PASS"
"""
import argparse
import copy
import importlib.util
import itertools
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "source/unitree_rl_lab/unitree_rl_lab"
MDP = SRC / "tasks/locomotion/mdp"
H12 = SRC / "tasks/locomotion/robots/h1_2"
MILE = Path.home() / "Projects/robot_projects/repos/aspired-isaac-lab/milestone_checkpoints/bal1_t29_2026-11-28/model_84274.pt"
PAD = REPO / "logs/p17_scaffold_2026-12-14/milestones/bal1_t29_enc13pad_2026-12-14/model_84274.pt"
BAL_TERMS = ["base_ang_vel", "projected_gravity", "joint_pos_rel", "joint_vel_rel", "last_action", "arm_pose_command"]
BAL_FRAME = [3, 3, 27, 27, 13, 14]
FAILS = []


def check(c, msg):
    sys.stdout.write(("  ok  " if c else "  FAIL ") + msg + "\n")       # not print: sections 3-5 capture print() to read the terms' lines
    if not c:
        FAILS.append(msg)


def load(path, name, package=None):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    if package is not None:
        m.__package__ = package
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


# ── stubs ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
class Rec:
    """a cfg record: attributes in insertion order (managers iterate __dict__)"""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __repr__(self):
        return f"Rec({self.__dict__})"


class ObservationTermCfg(Rec):
    pass


class EventTermCfg(Rec):
    pass


class CurriculumTermCfg(Rec):
    pass


class SceneEntityCfg(Rec):
    def __init__(self, name="robot", **kw):
        super().__init__(name=name, **kw)


class IKArmPoseCommandCfg(Rec):
    pass


def _fn(name):
    f = lambda *a, **k: None
    f.__name__ = name
    return f


def install_stubs():
    """isaaclab.managers, the unitree_rl_lab mdp namespace (+ the REAL curriculums.py, the REAL p17.py), the h1_2 siblings p17_env_cfg
    imports (study_bal1, gene_critic_offset, the p16d helpers) as recorders"""
    il = types.ModuleType("isaaclab")
    ilm = types.ModuleType("isaaclab.managers")
    ilm.ObservationTermCfg, ilm.EventTermCfg, ilm.CurriculumTermCfg, ilm.SceneEntityCfg = (ObservationTermCfg, EventTermCfg,
                                                                                           CurriculumTermCfg, SceneEntityCfg)
    il.managers = ilm
    sys.modules.update({"isaaclab": il, "isaaclab.managers": ilm})
    for n in ("unitree_rl_lab", "unitree_rl_lab.tasks", "unitree_rl_lab.tasks.locomotion"):
        sys.modules[n] = types.ModuleType(n)
        sys.modules[n].__path__ = []
    mdp = types.ModuleType("unitree_rl_lab.tasks.locomotion.mdp")
    mdp.__path__ = [str(MDP)]
    for n in ("randomize_encoder_offset", "joint_pos_rel_encoder", "projected_gravity", "base_ang_vel", "projected_gravity_imu_mount_env",
              "base_ang_vel_imu_mount_env", "s8_randomize_imu_mount", "reset_from_pose_bank", "reset_joints_by_scale", "bad_orientation"):
        setattr(mdp, n, _fn(n))
    mdp.RobustJointPositionAction = type("RobustJointPositionAction", (), {})
    sys.modules["unitree_rl_lab.tasks.locomotion.mdp"] = mdp
    sys.modules["unitree_rl_lab.tasks.locomotion"].mdp = mdp
    load(MDP / "curriculums.py", "unitree_rl_lab.tasks.locomotion.mdp.curriculums", "unitree_rl_lab.tasks.locomotion.mdp")
    # mdp/lm7f.py and mdp/adr.py need the simulator: their two entry points used by p17.py are stubbed (section 4 / 5 drive them)
    lm7f = types.ModuleType("unitree_rl_lab.tasks.locomotion.mdp.lm7f")
    sys.modules[lm7f.__name__] = lm7f
    adr = types.ModuleType("unitree_rl_lab.tasks.locomotion.mdp.adr")
    adr.get_adr = lambda env, name="adr": env.adr
    sys.modules[adr.__name__] = adr
    AS = load(MDP / "adr_state.py", "unitree_rl_lab.tasks.locomotion.mdp.adr_state", "unitree_rl_lab.tasks.locomotion.mdp")
    P17 = load(MDP / "p17.py", "unitree_rl_lab.tasks.locomotion.mdp.p17", "unitree_rl_lab.tasks.locomotion.mdp")
    mdp.p17 = P17
    # the h1_2 siblings as recorders
    pkg = "_p17_h12"
    sys.modules[pkg] = types.ModuleType(pkg)
    sys.modules[pkg].__path__ = []
    calls = []
    b1 = types.ModuleType(pkg + ".bal1_env_cfg")
    b1.study_bal1 = lambda cfg, **kw: calls.append(("study_bal1", kw))
    hd = types.ModuleType(pkg + ".balance_env_cfg_hipsarm_dr")
    hd.DR_LEG_JOINTS = [".*_hip_.*_joint", ".*_knee_joint", ".*_ankle_.*_joint", "torso_joint"]

    def gene_critic_offset(cfg):
        cfg.observations.critic.encoder_offset = ObservationTermCfg(func=_fn("encoder_offset_obs"), params={})
    hd.gene_critic_offset = gene_critic_offset
    p16d = types.ModuleType(pkg + ".balance_env_cfg_p16d")

    def _move_last(section, name):
        d = section.__dict__
        d[name] = d.pop(name)
    p16d._move_last = _move_last
    p16d._tilt_termination = lambda cfg: setattr(cfg.terminations, "bad_orientation", Rec(func=mdp.bad_orientation, params={"limit_angle": 0.8}))
    p16d._trunk_reset_asserts = lambda cfg: None
    for m in (b1, hd, p16d):
        sys.modules[m.__name__] = m
    E = load(H12 / "p17_env_cfg.py", pkg + ".p17_env_cfg", pkg)
    return SimpleNamespace(mdp=mdp, P17=P17, E=E, AS=AS, lm7f=lm7f, calls=calls)


# ── 1. the rung tables ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
WALK_ENV = Path.home() / "Projects/robot_projects/repos/aspired-isaac-lab/milestone_checkpoints/sr1_stick_hist_adr_2026-12-08/params/env.yaml"


def section1(S):
    E = S.E
    print("1. the encoder rung tables: ONE sequence, three ends (base = the walk's own ladder, mid, hi)")
    B, M, H = E.ENC_LEVELS, E.ENC_LEVELS_MID, E.ENC_LEVELS_HI
    check((len(B), len(M), len(H)) == (10, 13, 15) and M[:10] == B and H[:13] == M,
          f"base rungs 0..{len(B) - 1}, mid 0..{len(M) - 1}, hi 0..{len(H) - 1}: mid and hi continue the base sequence unchanged")
    import yaml
    walk = yaml.unsafe_load(open(WALK_ENV))
    wl = [dict(x) for x in walk["curriculum"]["enc_ladder"]["params"]["levels"]]
    w0 = dict(walk["events"]["encoder_offset"]["params"]["offset_range_per_joint"])
    check(wl == [dict(x) for x in E.ENC_WALK_RUNGS] and w0 == wl[0] and B[6:] == tuple(wl),
          "the walk's 4 rungs = sr1_stick_hist_adr's env.yaml curriculum.enc_ladder levels (read from the file), = base rungs 6-9")
    check(all(v == 0.010 for x in (B, M, H) for v in x[0].values()), "rung 0 = +-0.010 on every group (the parent's band)")
    f = [max(b[j] / a[j] for j in E.JOINT_GROUPS) for a, b in zip(H, H[1:])]
    check(max(f) <= 1.2501 and all(b[j] >= a[j] for a, b in zip(H, H[1:]) for j in E.JOINT_GROUPS),
          f"per-rung factor <= {max(f):.4f} (x1.25, the walk ladders' tested step); no joint ever narrows")
    check(M[-1][".*_ankle_roll_joint"] == 0.03794 and M[-1][".*_ankle_pitch_joint"] == 0.06 and M[-1][".*_knee_joint"] == 0.045,
          "mid top: ankle pitch 0.060, knee 0.045; ankle roll keeps the walk's 0.03794 (> mid's 0.035: a ladder never narrows)")
    check(H[-1] == {".*_ankle_pitch_joint": 0.09, ".*_hip_pitch_joint": 0.0675, ".*_knee_joint": 0.0675, ".*_hip_roll_joint": 0.0525,
                    ".*_ankle_roll_joint": 0.0525, ".*_hip_yaw_joint": 0.045, "torso_joint": 0.045}, f"hi top = 1.5 x mid's: {H[-1]}")
    sb = [E.sum_b2(x) * 1e3 for x in H]
    print(f"        sum b^2 (e-3): rung 0 {sb[0]:.2f}, base top (rung 9) {sb[9]:.2f}, mid top (12) {sb[12]:.2f}, hi top (14) {sb[14]:.2f}")
    print("        ankle pitch per rung: " + ", ".join(f"{x['.*_ankle_pitch_joint']:.4f}" for x in H))
    # coverage of the robot's L-R ankle-pitch gap 0.084 (n3best a -0.042): P(|o_L - o_R| >= g) = (1 - g / (2 b))^2 for g <= 2 b, else 0
    for k, name in ((9, "base"), (12, "mid"), (14, "hi")):
        b = H[k][".*_ankle_pitch_joint"]
        p = (1 - 0.084 / (2 * b)) ** 2 if 0.084 <= 2 * b else 0.0
        print(f"        {name} top b_ap {b:.4f}: P(|o_L - o_R| >= 0.084) = {p:.3f}; P(|o| >= 0.042) = {max(0.0, 1 - 0.042 / b):.2f}")


# ── 2. the genes on a stub cfg ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def stub_cfg(S):
    m = S.mdp
    O = lambda f, **kw: ObservationTermCfg(func=f, params={}, history_length=0, **kw)
    pol = Rec(concatenate_terms=True, concatenate_dim=-1, enable_corruption=True, history_length=None, flatten_history_dim=True,
              base_ang_vel=O(m.base_ang_vel), projected_gravity=O(m.projected_gravity), joint_pos_rel=O(m.joint_pos_rel_encoder),
              joint_vel_rel=O(_fn("joint_vel_rel")), last_action=O(_fn("last_action")), arm_pose_command=O(_fn("generated_commands")))
    cri = Rec(concatenate_terms=True, concatenate_dim=-1, history_length=None, base_lin_vel=O(_fn("base_lin_vel")),
              base_ang_vel=O(m.base_ang_vel), projected_gravity=O(m.projected_gravity), joint_pos_rel=O(_fn("joint_pos_rel")))
    ev = Rec(reset_base=EventTermCfg(func=_fn("reset_root_state_uniform"), mode="reset", params={}),
             reset_robot_joints=EventTermCfg(func=m.reset_joints_by_scale, mode="reset", params={}),
             capture_spawn_state=EventTermCfg(func=_fn("capture_spawn_state"), mode="reset", params={}),
             push_robot=EventTermCfg(func=_fn("push_by_setting_velocity"), mode="interval", params={}),
             encoder_offset=EventTermCfg(func=m.randomize_encoder_offset, mode="reset",
                                         params={"offset_range": (-0.01, 0.01),
                                                 "asset_cfg": SceneEntityCfg("robot", joint_names=list(sys.modules["_p17_h12.balance_env_cfg_hipsarm_dr"].DR_LEG_JOINTS))}))
    return Rec(observations=Rec(policy=pol, critic=cri), events=ev, curriculum=Rec(), terminations=Rec(),
               rewards=Rec(upright_bonus=Rec(weight=1.5, params={"std": 0.0314}), hand_still=Rec(weight=-2.3477, params={"sigma": 0.2})),
               actions=Rec(JointPositionAction=Rec(class_type=m.RobustJointPositionAction)),
               commands=Rec(arm_pose_command=IKArmPoseCommandCfg(max_joint_speed=1.2)), sim=Rec(dt=0.005))


def flat(x, pre=""):
    """{dotted path: value} of a stub cfg (funcs by name, tuples as lists)"""
    out = {}
    if isinstance(x, Rec):
        for k, v in x.__dict__.items():
            out.update(flat(v, f"{pre}{k}."))
        out[pre + "__order__"] = list(x.__dict__)
    elif isinstance(x, dict):
        for k, v in x.items():
            out.update(flat(v, f"{pre}{k}."))
    elif isinstance(x, (list, tuple)):
        out[pre[:-1]] = [flat(v) if isinstance(v, (Rec, dict)) else v for v in x]
    elif callable(x):
        out[pre[:-1]] = getattr(x, "__name__", repr(x))
    else:
        out[pre[:-1]] = x
    return out


def diff(a, b):
    fa, fb = flat(a), flat(b)
    return sorted(k for k in set(fa) | set(fb) if fa.get(k, "<absent>") != fb.get(k, "<absent>"))


def section2(S):
    print("2. the genes on a stub cfg (the smokes' env.yaml diff is the real lineage proof)")
    E = S.E
    bal1 = dict(hand_still_w=-2.3477, upright_bonus_w=1.5)
    base = stub_cfg(S)
    rows = {"ctrl": {}, "hist": dict(history_length=5), "enc": dict(enc_ladder=True), "hist_enc": dict(history_length=5, enc_ladder=True),
            "hist10_enc": dict(history_length=10, enc_ladder=True), "hist_enc_crit": dict(history_length=5, enc_ladder=True, critic_offset=True),
            "hist_enc_mid": dict(history_length=5, enc_ladder=True, enc_top="mid"),
            "hist_enc_hi": dict(history_length=5, enc_ladder=True, enc_top="hi"), "hist_enc_imu": dict(history_length=5, enc_ladder=True, imu_mount=True),
            "bank": dict(bank=True), "hist_bank": dict(history_length=5, bank=True),
            "hist_enc_bank": dict(history_length=5, enc_ladder=True, bank=True)}
    got = {}
    for name, kw in rows.items():
        c = stub_cfg(S)
        S.calls.clear()
        E.study_p17(c, **bal1, **kw)
        check(S.calls == [("study_bal1", bal1)], f"{name}: study_bal1 called once with the parent's keywords")
        got[name] = set(diff(base, c))
    enc = got["enc"]                                                     # what the ladder gene touches (checked below)
    check(got["ctrl"] == set(), "ctrl: every option off = study_bal1 alone, the cfg untouched")
    check(got["hist"] == {"observations.policy.history_length"}, f"hist: only policy.history_length ({sorted(got['hist'])})")
    check(all(k.startswith(("events.encoder_offset.params", "curriculum.")) for k in enc), f"enc: only the encoder event's per-joint table + "
                                                                                          f"curriculum.enc_ladder ({sorted(enc)})")
    check(got["hist_enc"] == got["hist"] | got["enc"], "hist_enc = hist U enc")
    check(got["hist10_enc"] == got["hist_enc"], "hist10_enc touches the same fields as hist_enc (history 10 instead of 5)")
    crit = got["hist_enc_crit"] - got["hist_enc"]
    check(all(k.startswith("observations.critic.") for k in crit) and got["hist_enc_crit"] >= got["hist_enc"],
          f"hist_enc_crit = hist_enc + the critic's encoder_offset term only ({sorted(crit)})")
    check(got["hist_enc_hi"] == got["hist_enc"] == got["hist_enc_mid"], "hist_enc_mid / _hi touch the same fields as hist_enc (only the "
                                                                         "levels value differs: the same sequence, longer)")
    imu = got["hist_enc_imu"] - got["hist_enc"]
    check(imu == {"events.s8_imu_mount.func", "events.s8_imu_mount.mode", "events.s8_imu_mount.params.roll_range",
                  "events.s8_imu_mount.params.pitch_range", "events.s8_imu_mount.__order__",
                  "events.__order__", "observations.policy.base_ang_vel.func", "observations.policy.projected_gravity.func"},
          f"hist_enc_imu = hist_enc + the IMU event + the policy's two IMU funcs ({sorted(imu)})")
    bank = got["bank"]
    check(all(k.startswith(("events.reset_pose_bank", "events.__order__", "terminations.")) for k in bank),
          f"bank: only events.reset_pose_bank, the event order (capture re-appended) and the tilt termination ({sorted(bank)})")
    check(got["hist_bank"] == got["hist"] | got["bank"] and got["hist_enc_bank"] == got["hist"] | got["enc"] | got["bank"],
          "hist_bank = hist U bank; hist_enc_bank = hist U enc U bank")
    # values
    c = stub_cfg(S)
    E.study_p17(c, **bal1, history_length=5, enc_ladder=True, enc_top="hi", imu_mount=True, critic_offset=True, bank=True)
    lad = c.curriculum.enc_ladder.params
    check(len(lad["levels"]) == 15 and lad["hold_until_step"] == (84274 + 400) * 24 and lad["min_hold_steps"] == 200 * 24
          and c.events.encoder_offset.params["offset_range_per_joint"] == E.ENC_LEVELS[0],
          f"ladder params: 15 levels (hi), hold_until_step {lad['hold_until_step']} = (84274 + 400) x 24, min_hold 4800 steps, rung 0 in the event")
    order = [k for k, v in c.events.__dict__.items() if v.mode == "reset"]
    check(order[-2:] == ["reset_pose_bank", "capture_spawn_state"] and order.index("reset_robot_joints") < order.index("reset_pose_bank"),
          f"reset order with the bank: {order}")
    check(c.events.reset_pose_bank.func is S.P17.reset_from_pose_bank_arm and c.events.reset_pose_bank.params["prob"] == 0.3
          and c.events.reset_pose_bank.params["command_name"] == "arm_pose_command", "bank event = reset_from_pose_bank_arm, prob 0.3")
    check(c.events.s8_imu_mount.params == {"roll_range": (-0.003913, 0.003913), "pitch_range": (-0.027388, 0.0)}
          and c.observations.critic.projected_gravity.func is S.mdp.projected_gravity, "IMU: the walk's ranges; the critic keeps the truth")
    for bad, kw in (("enc_top without the ladder", dict(enc_top="mid")), ("an unknown enc_top", dict(enc_ladder=True, enc_top="x")), ("bank_prob with bank off", dict(bank_prob=0.5)),
                    ("history 16", dict(history_length=16))):
        try:
            E.study_p17(stub_cfg(S), **bal1, **kw)
            check(False, f"refused: {bad}")
        except AssertionError:
            check(True, f"refused: {bad}")
    c = stub_cfg(S)
    E.study_p17(c, **bal1, enc_ladder=True)
    try:
        E.gene_enc_ladder_p17(c)
        check(False, "a second ladder on top is refused")
    except AssertionError:
        check(True, "a second ladder on top is refused (the parent's one band asserted)")


# ── 3. the ladder gate ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
class LadderEnv:
    def __init__(self, n=512, T=100, dt=0.02, levels=None):
        self.num_envs, self.device, self.max_episode_length, self.step_dt = n, "cpu", T, dt
        self.common_step_counter = 0
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        self.reward_manager = SimpleNamespace(_episode_sums={"upright_bonus": torch.zeros(n), "hand_still": torch.zeros(n)})
        self.termination_manager = SimpleNamespace(time_outs=torch.zeros(n, dtype=torch.bool))
        self._ev = {"encoder_offset": SimpleNamespace(params={})}
        self.event_manager = SimpleNamespace(get_term_cfg=lambda name: self._ev[name])
        self.g = torch.Generator().manual_seed(7)

    def end(self, ids, q, timed_out):
        """episodes of ids end: length T (time-out) or T/2 (fall); sums give q_e = q (upright q + 0.5, hand_still -0.5 per second)"""
        L = torch.where(timed_out, torch.full_like(ids, self.max_episode_length), torch.full_like(ids, self.max_episode_length // 2))
        self.episode_length_buf[ids] = L
        self.termination_manager.time_outs[ids] = timed_out
        sec = L.float() * self.step_dt
        self.reward_manager._episode_sums["upright_bonus"][ids] = (q + 0.5) * sec
        self.reward_manager._episode_sums["hand_still"][ids] = -0.5 * sec


def ladder_call(P17, env, kw, ids, q, to):
    env.end(ids, q, to)
    return P17.encoder_offset_ladder_still(env, ids, **kw)


def section3(S):
    print("3. the ladder gate (encoder_offset_ladder_still)")
    P17, E = S.P17, S.E
    env = LadderEnv()
    kw = dict(levels=E.ENC_LEVELS, survive_frac=0.9, pass_frac=0.9, ref_pct=0.05, ref_min=256, min_hold_steps=200, hold_until_step=300)
    g = env.g
    ids = lambda: torch.randperm(env.num_envs, generator=g)[:64]
    good = lambda n, shift=0.0: 1.0 + shift + 0.1 * torch.randn(n, generator=g)
    log = P17.encoder_offset_ladder_still(env, None, **kw)                # compute(None): the run's first step = 0
    check(env._p17_enc_ladder["first_step"] == 0 and log["level"] == 0.0 and env._ev["encoder_offset"].params["offset_range_per_joint"]
          == {k: float(v) for k, v in E.ENC_LEVELS[0].items()}, "first call: rung 0 written into the event")
    env.common_step_counter = 50
    ladder_call(P17, env, kw, ids(), good(64), torch.ones(64, dtype=torch.bool))
    check(env._p17_enc_ladder["n"] == 0, "an episode ending within the first max_episode_length steps (begun before the run) is not scored")
    lines = []
    import builtins
    orig = builtins.print
    builtins.print = lambda *a, **k: lines.append(" ".join(str(x) for x in a))
    try:
        for s in range(105, 305, 5):                                      # rung-0 window, boundaries at 200 (before hold_until) and 300
            env.common_step_counter = s
            log = ladder_call(P17, env, kw, ids(), good(64), torch.ones(64, dtype=torch.bool))
            if s == 200:
                n200 = env._p17_enc_ladder["n"]
        st = env._p17_enc_ladder
        ref_ok = st["ref"] is not None and abs(st["thr"] - (1.0 - 1.645 * 0.1)) < 0.03
        check(n200 > 0 and st["checks"] == 1, f"boundary 200 < hold_until 300: no decision, window kept ({n200} episodes); one decision at 300")
        check(ref_ok and st["level"] == 1, f"REFERENCE at 300: Q05 = {st['thr']:.4f} (N(1, 0.1): 0.8355) over {st['ref']['n']} episodes; "
                                           f"pass {st['last_pass']:.3f} ~ 0.95 by construction -> PROMOTED to rung 1")
        check(env._ev["encoder_offset"].params["offset_range_per_joint"] == {k: float(v) for k, v in E.ENC_LEVELS[1].items()},
              "rung 1 written into the event's offset_range_per_joint")
        # a 1 sd decline: p = P(z >= -0.645) = 0.74 -> HELD
        for s in range(305, 505, 5):
            env.common_step_counter = s
            ladder_call(P17, env, kw, ids(), good(64, -0.1), torch.ones(64, dtype=torch.bool))
            if s in (400, 495):
                win = {**locals().get("win", {}), s: st["n"]}
        check(win[400] == 0 and win[495] == 19 * 64, f"clean window: the episodes ending within T = 100 steps after the promotion at 300 "
                                                    f"are not scored ({win[400]} at step 400); from 405 on they are ({win[495]} by 495)")
        check(st["level"] == 1 and 0.68 < st["last_pass"] < 0.80 and st["last_survive"] == 1.0,
              f"stillness down 1 sd (survival 1.0): pass {st['last_pass']:.3f} (expected 0.74) < 0.90 -> HELD at rung 1")
        # survival 0.85 with a still stance -> HELD
        for s in range(505, 605, 5):
            env.common_step_counter = s
            to = torch.rand(64, generator=g) >= 0.15
            ladder_call(P17, env, kw, ids(), good(64), to)
        check(st["level"] == 1 and 0.80 < st["last_survive"] < 0.90 and st["last_pass"] > 0.9,
              f"survival {st['last_survive']:.3f} < 0.90 (stillness pass {st['last_pass']:.3f}) -> HELD")
        # 0.2 sd decline: p = P(z >= -1.445) = 0.926 -> PROMOTED; several calls at the boundary step: one decision
        for s in range(605, 705, 5):
            env.common_step_counter = s
            ladder_call(P17, env, kw, ids(), good(64, -0.02), torch.ones(64, dtype=torch.bool))
        c0 = st["checks"]
        for _ in range(3):
            ladder_call(P17, env, kw, ids(), good(64), torch.ones(64, dtype=torch.bool))
        check(st["level"] == 2 and st["checks"] == c0, f"0.2 sd decline: pass {st['last_pass']:.3f} (expected 0.93) -> PROMOTED to rung 2; "
                                                       f"3 more calls at the same step: no second decision")
        # hold: a boundary 100 steps after a promotion (< min_hold 200) does not decide
        for s in range(705, 805, 5):
            env.common_step_counter = s
            ladder_call(P17, env, kw, ids(), good(64), torch.ones(64, dtype=torch.bool))
        check(st["level"] == 2 and st["checks"] == c0, "boundary 800, 100 steps after the promotion at 700 (< min_hold 200): no decision")
        for s in range(805, 3005, 5):                                     # climb to the top and stay
            env.common_step_counter = s
            ladder_call(P17, env, kw, ids(), good(64), torch.ones(64, dtype=torch.bool))
        check(st["level"] == 9 and any("TOP rung 9" in x for x in lines), f"good stillness climbs one rung per 200-step hold to the top "
                                                                         f"(level {st['level']}) and stays ('TOP' logged)")
        # ref_min defers
        env2 = LadderEnv()
        P17.encoder_offset_ladder_still(env2, None, **kw)
        for s in range(105, 405, 50):                                     # 105 .. 355: the eligible boundary 300 is checked at 305
            env2.common_step_counter = s
            ladder_call(P17, env2, kw, torch.arange(10), good(10), torch.ones(10, dtype=torch.bool))
        check(env2._p17_enc_ladder["thr"] is None and env2._p17_enc_ladder["level"] == 0 and any("< 256" in x for x in lines),
              f"a reference under ref_min ({env2._p17_enc_ladder['n']} episodes < 256): no decision, the window kept")
        # a DECISION needs ref_min episodes too (the liveness smoke of 2026-12-14 decided rungs 2 and 3 on ONE episode each)
        env3 = LadderEnv()
        P17.encoder_offset_ladder_still(env3, None, **kw)
        for s in range(105, 305, 5):
            env3.common_step_counter = s
            ladder_call(P17, env3, kw, ids(), good(64), torch.ones(64, dtype=torch.bool))
        st3 = env3._p17_enc_ladder
        for s in (450, 500):                                              # one episode each, the eligible boundary 500 crossed
            env3.common_step_counter = s
            ladder_call(P17, env3, kw, torch.arange(1), good(1), torch.ones(1, dtype=torch.bool))
        held = (st3["level"], st3["checks"], st3["n"])
        for s in range(505, 605, 5):
            env3.common_step_counter = s
            ladder_call(P17, env3, kw, ids(), good(64), torch.ones(64, dtype=torch.bool))
        check(held == (1, 1, 2) and any("window has 2 episodes (< 256): no decision" in x for x in lines)
              and st3["level"] == 2 and st3["checks"] == 2,
              f"after a promotion, a boundary with a 2-episode window: no decision, window kept (level, checks, n = {held}); "
              f"the next boundary with {64 * 20 + 2} episodes decides (level {st3['level']})")
        # resume: compute(None) restarts first_step / hold_start (the rung itself restarts with a new env: the known warm-start reset)
        P17.encoder_offset_ladder_still(env, None, **kw)
        check(st["first_step"] == env.common_step_counter and st["hold_start"] == env.common_step_counter,
              "compute(None) on a resume: first_step / hold_start = now (partial episodes skipped again)")
    finally:
        builtins.print = orig
    for x in lines:
        if "REFERENCE" in x or "HELD" in x:
            print("        " + x[:220])
            break
    lg = P17._ladder_log(st, E.ENC_LEVELS)
    check(set(lg) == {"level", "b_max", "survive", "pass", "q_thr", "ref_ready", "q_mean", "window_n", "checks"} and lg["b_max"] == 0.042035,
          f"log dict keys (Curriculum/enc_ladder/<key>), b_max at the top {lg['b_max']}")


# ── 4. the bank's arm command ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def section4(S):
    print("4. the bank event's arm command (reset_from_pose_bank_arm)")
    n, arm = 256, list(range(13, 27))
    g = torch.Generator().manual_seed(3)

    def fake_bank(env, env_ids, bank, prob, pos_noise, vel_noise, xy_range, asset_cfg):
        pick = env_ids[torch.rand(len(env_ids), generator=g) < prob]
        env.scene["robot"].data.joint_pos[pick] = torch.rand(len(pick), 27, generator=g) * 0.8 - 0.4
        return pick
    S.lm7f.reset_from_pose_bank = fake_bank
    asset = SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros(n, 27)))
    cmd = SimpleNamespace(joint_targets=torch.full((n, 14), 0.7), all_arm_joint_ids=arm)
    env = SimpleNamespace(num_envs=n, device="cpu", scene={"robot": asset}, command_manager=SimpleNamespace(get_term=lambda name: cmd))
    lines = []
    import builtins
    orig = builtins.print
    builtins.print = lambda *a, **k: lines.append(" ".join(str(x) for x in a))
    try:
        tot = 0
        for _ in range(40):
            ids = torch.randperm(n, generator=g)[:64]
            before = cmd.joint_targets.clone()
            pick = S.P17.reset_from_pose_bank_arm(env, ids, "bank.pt", prob=0.3, asset_cfg=SceneEntityCfg("robot"))
            other = torch.ones(n, dtype=torch.bool)
            other[pick] = False
            ok = torch.equal(cmd.joint_targets[pick], asset.data.joint_pos[pick][:, arm]) and torch.equal(cmd.joint_targets[other], before[other])
            tot += int(not ok)
    finally:
        builtins.print = orig
    B = env._p17_bank
    check(tot == 0, "40 reset calls: the picked envs' arm command = their arm joints just written, every other env's command untouched")
    check(abs(B["picked"] / B["resets"] - 0.3) < 0.04, f"picked share {B['picked']} / {B['resets']} = {B['picked'] / B['resets']:.3f} (prob 0.3)")
    check(any("max |cmd - q_arm| 0.0e+00" in x for x in lines), "the proof line prints max |cmd - q_arm| = 0: " + (lines[0][:150] if lines else ""))


# ── 5. ADR: the joint three-quality rule (AdrStateMulti) + the walk's rules unchanged ─────────────────────────────────────────────────
ADR_FILES = ["source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/mdp/adr.py",
             "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/mdp/adr_state.py",
             "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/h1_2/adr_ranges.py",
             "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/h1_2/adr_env_cfg.py"]


def walk_stream(AdrState, rule, seed=5, rounds=12, n=512, T=40):
    """a synthetic walk-like ADR stream (varying standing share f_s, q ~ 0.92 f_s + 0.21 (1 - f_s) + noise, some falls): -> (decisions,
    state_dict, log_dict) of AdrState(rule)"""
    kw = dict(rule="quantile", q_pct=0.05, ref_n=256) if rule == "quantile" else {}
    a = AdrState(["stick", "gain"], {"stick": {"j": [1.8, 2.2, 1.0, 3.0]}, "gain": {"k": [0.95, 1.05, 0.8, 1.2]}}, n, "cpu",
                 init={"stick": 0.0, "gain": 0.0}, n_buffer=32, **kw)
    g = torch.Generator().manual_seed(seed)
    ids = torch.arange(n)
    for rnd in range(rounds):
        k, side = a.assign(n, generator=g)
        a.begin_episodes(ids, k, side, torch.ones(n, dtype=torch.bool) if rnd else torch.zeros(n, dtype=torch.bool))
        share = torch.rand(n, generator=g)
        for _ in range(T):
            stand = torch.rand(n, generator=g) < share
            if rule == "quantile":                                     # the rho rule has no step counter
                a.count_steps(stand)
        f = a.env_stand / T if rule == "quantile" else share
        q = 0.92 * f + 0.21 * (1 - f) + 0.05 * torch.randn(n, generator=g) - (0.08 if rnd >= 8 else 0.0) * (k >= 0).float()
        to = torch.rand(n, generator=g) > 0.02
        a.end_episodes(ids, to, q, torch.full((n,), float(T)))
    return list(a.decisions), a.state_dict(), a.log_dict()


class MultiEnv:
    """the env pieces adr_gate_still / adr_count_all read; the three qualities written straight into the episode sums"""

    def __init__(self, a, n, T=50, dt=0.02, weights=None):
        self.num_envs, self.device, self.adr, self.step_dt, self.common_step_counter = n, "cpu", a, dt, 0
        self.T = T
        self.w = dict(weights or {"hand_still": -2.3477, "upright_bonus": 1.5, "torso_lin_vel_xy": -8.6099})
        self.reward_manager = SimpleNamespace(_episode_sums={t: torch.zeros(n) for t in self.w},
                                              get_term_cfg=lambda t: Rec(weight=self.w[t], params={"std": 0.0314}))
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        self.termination_manager = SimpleNamespace(time_outs=torch.zeros(n, dtype=torch.bool))


MU = torch.tensor([-0.50, 1.40, -0.20])        # income /s: hand_still, upright_bonus, torso_lin_vel_xy (higher = better each)
SD = torch.tensor([0.08, 0.05, 0.04])


def multi_round(P17, env, g, corr=0.0, shift=None, to_rate=1.0):
    """one round: every env ends one episode; edges (k >= 0) get the per-quality shift in sd units (negative = worse) -> the decisions"""
    a, n = env.adr, env.num_envs
    ids = torch.arange(n)
    k, side = a.assign(n, generator=g)
    a.begin_episodes(ids, k, side, torch.ones(n, dtype=torch.bool))
    for _ in range(env.T):
        P17.adr_count_all(env, None)
    z0 = torch.randn(n, 1, generator=g)
    z = (corr ** 0.5) * z0 + ((1 - corr) ** 0.5) * torch.randn(n, 3, generator=g)     # equicorrelated N(0, 1) with corr
    if shift is not None:
        z = z + (k >= 0).float().unsqueeze(1) * torch.tensor(shift).unsqueeze(0)
    Q = MU + SD * z
    sec = env.T * env.step_dt
    for j, t in enumerate(P17.ADR_QUALITY_TERMS):
        env.reward_manager._episode_sums[t][:] = Q[:, j] * sec
    env.episode_length_buf[:] = env.T
    env.termination_manager.time_outs[:] = torch.rand(n, generator=g) < to_rate
    env.common_step_counter += env.T
    nd = a.n_decisions
    P17.adr_gate_still(env, ids)
    return a.decisions[-(a.n_decisions - nd):] if a.n_decisions > nd else []


def pass_rates(a, before):
    """(nominal, edge) pass share of the episodes scored since `before` = (score_n, score_s) copies"""
    n0, s0 = before
    dn = [x - y for x, y in zip(a.score_n, n0)]
    ds = [x - y for x, y in zip(a.score_s, s0)]
    return ds[-1] / max(1, dn[-1]), sum(ds[:-1]) / max(1, sum(dn[:-1]))


def section5(S):
    print("5. ADR: the joint three-quality rule quantile_multi (AdrStateMulti) + the walk's rules unchanged")
    import builtins
    import hashlib
    import subprocess
    from statistics import NormalDist

    P17, AS = S.P17, S.AS
    # (a) the walk's path: the four ADR files == HEAD byte for byte, nothing patched, and HEAD's AdrState gives the same outputs
    diff_out = subprocess.run(["git", "-C", str(REPO), "diff", "--numstat", "HEAD", "--"] + ADR_FILES, capture_output=True, text=True)
    check(diff_out.returncode == 0 and diff_out.stdout.strip() == "",
          f"(a) git diff HEAD of mdp/adr.py, mdp/adr_state.py, adr_ranges.py, adr_env_cfg.py: 0 lines ({diff_out.stdout.strip() or 'empty'})")
    head_src = subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:{ADR_FILES[1]}"], capture_output=True, text=True).stdout
    work_src = (REPO / ADR_FILES[1]).read_text()
    check(hashlib.md5(head_src.encode()).hexdigest() == hashlib.md5(work_src.encode()).hexdigest(),
          f"(a) adr_state.py md5 == HEAD's ({hashlib.md5(work_src.encode()).hexdigest()})")
    H = types.ModuleType("_adr_state_head")
    exec(compile(head_src, "adr_state.py@HEAD", "exec"), H.__dict__)
    for rule in ("quantile", "rho"):
        d_head, sd_head, log_head = walk_stream(H.AdrState, rule)
        d_work, sd_work, log_work = walk_stream(AS.AdrState, rule)
        check(d_head == d_work and sd_head == sd_work and log_head == log_work and len(d_work) > 0,
              f"(a) walk rule {rule!r}: HEAD's AdrState and the working tree's give the same {len(d_work)} decisions, state_dict, log")
    own = [f for f in vars(AS.AdrState).values() if callable(f)]
    check(all(f.__module__ == AS.__name__ for f in own) and issubclass(P17.AdrStateMulti, AS.AdrState)
          and P17.AdrStateMulti.end_episodes is not AS.AdrState.end_episodes,
          f"(a) importing p17 patches nothing: all {len(own)} AdrState methods are adr_state's; the joint rule lives on the subclass only")
    try:
        AS.AdrState(["stick"], {"stick": {"j": [1, 2, 0, 3]}}, 4, "cpu", rule=P17.MULTI_RULE)
        check(False, "(a) AdrState itself refuses rule 'quantile_multi' (mdp/adr.py get_adr cannot run it by accident)")
    except AssertionError:
        check(True, "(a) AdrState itself refuses rule 'quantile_multi' (mdp/adr.py get_adr cannot run it by accident)")

    # (b) nominal pass ~ 0.95 by construction; (c) one quality worse alone drops the edge pass
    lines = []
    orig = builtins.print
    builtins.print = lambda *a_, **k: lines.append(" ".join(str(x) for x in a_))
    res = {}
    try:
        for corr in (0.0, 0.5):
            n = 4096
            a = P17.AdrStateMulti(["stick"], {"stick": {"left_knee_joint": [1.8, 2.2, 1.0, 3.0]}}, n, "cpu", init={"stick": 0.0},
                                  p_boundary=0.25, n_buffer=256, t_hi=0.9, t_lo=0.6, delta=0.05, rule=P17.MULTI_RULE, q_pct=0.05,
                                  ref_n=2048, quality_terms=P17.ADR_QUALITY_TERMS)
            env = MultiEnv(a, n)
            g = torch.Generator().manual_seed(21 + int(10 * corr))
            for _ in range(2):
                multi_round(P17, env, g, corr)                       # fills the ring (3072 nominal per round)
            b0 = (list(a.score_n), list(a.score_s))
            dec = sum((multi_round(P17, env, g, corr) for _ in range(6)), [])
            nom, edge = pass_rates(a, b0)
            Qr = a.ref.entries()
            sep = float(((Qr >= torch.quantile(Qr, 0.05, dim=0)).all(dim=1)).double().mean())   # three separate 5 % cuts on the ring
            res[corr] = dict(nom=nom, edge=edge, s05=a.ref.s05, widen=sum(d[2] >= a.t_hi for d in dec), n_dec=len(dec), sep=sep,
                             w=a.w["stick"])
            for j, t in enumerate(P17.ADR_QUALITY_TERMS):
                for delta in (0.5, 2.0):
                    shift = [0.0, 0.0, 0.0]
                    shift[j] = -delta
                    fb0 = list(a.fail_by)
                    b0 = (list(a.score_n), list(a.score_s))
                    dec = sum((multi_round(P17, env, g, corr, shift) for _ in range(4)), [])
                    nom_d, edge_d = pass_rates(a, b0)
                    fb = [x - y for x, y in zip(a.fail_by, fb0)]
                    res[(corr, t, delta)] = dict(nom=nom_d, edge=edge_d, shrink=sum(d[4] < d[3] for d in dec), widen=sum(d[4] > d[3] for d in dec),
                                                 fail_share=fb[j] / max(1, sum(fb)))
            if corr == 0.0:
                a0, env0 = a, env
    finally:
        builtins.print = orig
    nd = NormalDist()
    s05_ind = 1 - 0.95 ** (1 / 3)
    for corr in (0.0, 0.5):
        r = res[corr]
        check(0.93 <= r["nom"] <= 0.97 and 0.93 <= r["edge"] <= 0.97,
              f"(b) corr {corr}: nominal pass {r['nom']:.3f}, unchanged edges {r['edge']:.3f} (~0.95 by construction); s05 {r['s05']:.4f}"
              + (f" (independent theory 1 - 0.95^(1/3) = {s05_ind:.4f})" if corr == 0.0 else ""))
        check(r["widen"] >= 1 and r["widen"] == r["n_dec"],
              f"(b) corr {corr}: unchanged edges pass >= t_hi in {r['widen']} of {r['n_dec']} decisions (WIDEN, then hold at w_max: w -> "
              f"{r['w']:g}); three SEPARATE 5 % cuts "
              f"would pass only {r['sep']:.3f} of the same nominal ring (< t_hi 0.9 when independent)")
    check(abs(res[0.0]["s05"] - s05_ind) < 0.006 and res[0.0]["sep"] < 0.9, f"(b) independent: s05 {res[0.0]['s05']:.4f} ~ {s05_ind:.4f}; "
          f"separate cuts {res[0.0]['sep']:.3f} ~ 0.95^3 = 0.857")
    for corr in (0.0, 0.5):
        for t in P17.ADR_QUALITY_TERMS:
            r5, r2 = res[(corr, t, 0.5)], res[(corr, t, 2.0)]
            pred = (1 - s05_ind) ** 2 * nd.cdf(nd.inv_cdf(1 - s05_ind) - 2.0) if corr == 0.0 else None
            check(r2["edge"] < 0.75 and r2["shrink"] >= 1 and r2["fail_share"] > 0.8 and r5["edge"] < res[corr]["edge"] and 0.93 <= r2["nom"] <= 0.97,
                  f"(c) corr {corr}: {t} ALONE worse on the edges: 0.5 sd -> edge pass {r5['edge']:.3f}, 2 sd -> {r2['edge']:.3f}"
                  + (f" (theory {pred:.3f})" if pred is not None else "") + f", {r2['shrink']} SHRINK; {r2['fail_share']:.2f} of the failed "
                  f"edges had {t} as their worst rank; nominal stays {r2['nom']:.3f}")
    r5 = res[(0.0, "torso_lin_vel_xy", 0.5)]
    pred5 = (1 - s05_ind) ** 2 * nd.cdf(nd.inv_cdf(1 - s05_ind) - 0.5)
    check(abs(r5["edge"] - pred5) < 0.03, f"(c) independent, one quality 0.5 sd worse: edge pass {r5['edge']:.3f} vs theory "
          f"0.983^2 x Phi(2.122 - 0.5) = {pred5:.3f} (>= 0.9: still widens; the single-quality rule's tolerance was 0.3 sd)")
    # direction: a faster torso (more negative income) ranks LOWER; a stiller hand ranks higher
    q_hi = torch.tensor([[MU[0], MU[1], MU[2] - 0.2]], dtype=torch.float64)
    q_lo = torch.tensor([[MU[0], MU[1], MU[2] + 0.05]], dtype=torch.float64)
    s_fast, w_fast = a0.ref.score(q_hi)
    s_slow, _ = a0.ref.score(q_lo)
    check(float(s_fast) < float(s_slow) and int(w_fast) == 2, f"(c) a faster torso (income {float(MU[2] - 0.2):.2f} /s) scores min rank "
          f"{float(s_fast):.4f} (worst = torso_lin_vel_xy), a slower one {float(s_slow):.4f}")
    check(a0.count_mismatch == 0 and any(x.startswith("[p17 adr]") and "WIDEN" in x for x in lines),
          f"step-count mismatches {a0.count_mismatch}; decision line: " + next((x[:240] for x in lines if "WIDEN" in x), ""))
    # checkpoint round trip, a non-multi state, a weight change
    sd = a0.state_dict()
    b = P17.AdrStateMulti(["stick"], {"stick": {"left_knee_joint": [1.8, 2.2, 1.0, 3.0]}}, 8, "cpu", init={"stick": 0.0}, n_buffer=256,
                          rule=P17.MULTI_RULE, q_pct=0.05, ref_n=2048)
    msg = b.load_state_dict(sd)
    check(b.ref.ready and abs(b.ref.s05 - a0.ref.s05) < 1e-12 and b.w == a0.w and b.settings()["rule"] == P17.MULTI_RULE
          and torch.equal(b.ref.entries(), a0.ref.entries()), f"checkpoint round trip: ring, s05, widths restored ({msg[:120]}...)")
    msg = b.load_state_dict(None)
    check(not b.ref.ready and b.w["stick"] == 0.0 and "no matching reference" in msg, "no ADR state (the bal1_t29 warm start): init widths, empty ring")
    env0.w["upright_bonus"] = 2.0
    builtins.print = lambda *a_, **k: None
    try:
        P17.adr_gate_still(env0, None)
    finally:
        builtins.print = orig
    check(a0.ref.count == 0 and a0.kernel_changes == 1, "a quality-term weight change clears the reference ring (qualities incomparable)")


# ── 6. the warm start (real checkpoints, real rsl_rl) ───────────────────────────────────────────────────────────────────────────────
def make_actor(D):
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    obs = TensorDict({"policy": torch.zeros(2, D)}, batch_size=[2])
    return MLPModel(obs, {"actor": ["policy"]}, "actor", 13, [512, 256, 128], "elu", False,
                    {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"})


def make_critic(D):
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    obs = TensorDict({"critic": torch.zeros(2, D)}, batch_size=[2])
    return MLPModel(obs, {"critic": ["critic"]}, "critic", 1, [512, 256, 128], "elu", False, None)


def stub_env(H):
    cfgs = [SimpleNamespace(history_length=H, flatten_history_dim=True) for _ in BAL_TERMS]
    om = SimpleNamespace(active_terms={"policy": BAL_TERMS}, _group_obs_term_cfgs={"policy": cfgs},
                         group_obs_term_dim={"policy": [(d * max(1, H),) for d in BAL_FRAME]})
    return SimpleNamespace(observation_manager=om)


def stub_runner(Da, Dc):
    from rsl_rl.algorithms import PPO

    a, c = make_actor(Da), make_critic(Dc)
    al = SimpleNamespace(actor=a, critic=c, rnd=None, optimizer=torch.optim.Adam(itertools.chain(a.parameters(), c.parameters()), lr=3e-4))
    al.load = lambda d, cfg, strict: PPO.load(al, d, cfg, strict)
    return SimpleNamespace(alg=al, device="cpu", current_learning_iteration=0)


def section6(HW, mile, pad):
    print(f"6. warm start: bal1_t29 {mile.name} and its padded transplant through maybe_load_with_history + rsl_rl PPO.load")
    ck = torch.load(mile, map_location="cpu", weights_only=False)
    cp = torch.load(pad, map_location="cpu", weights_only=False)
    check(tuple(ck["actor_state_dict"]["mlp.0.weight"].shape) == (512, 87) and tuple(ck["critic_state_dict"]["mlp.0.weight"].shape) == (512, 117)
          and tuple(cp["critic_state_dict"]["mlp.0.weight"].shape) == (512, 130) and ck["iter"] == cp["iter"] == 84274,
          "parent: actor 87, critic 117 inputs; transplant: critic 130; both iteration 84274")
    par = make_actor(87)
    par.load_state_dict(ck["actor_state_dict"], strict=True)
    par.eval()
    pcrit = make_critic(117)
    pcrit.load_state_dict(ck["critic_state_dict"], strict=True)
    g = torch.Generator().manual_seed(5)
    for H, path, Dc, what in ((5, mile, 117, "hist rows: the parent"), (5, pad, 130, "hist_enc_crit: the transplant"),
                              (10, mile, 117, "hist10_enc: the parent")):
        r = stub_runner(87 * H, Dc)
        logs = []
        done = HW.maybe_load_with_history(stub_env(H), r, str(path), log=lambda *a, **k: logs.append(a[0]))
        r.alg.actor.eval()
        gap = HW.max_action_gap(par, r.alg.actor, BAL_FRAME, [H] * 6, n=512, seed=4, col_scale=torch.full((87,), 2.0), dtype=torch.float64)
        x = torch.randn(1024, 117, generator=g, dtype=torch.float64)
        o = (torch.rand(1024, Dc - 117, generator=g, dtype=torch.float64) - 0.5) * 0.2
        c64, p64 = copy.deepcopy(r.alg.critic).double(), copy.deepcopy(pcrit).double()
        with torch.no_grad():
            v0, v1 = p64.mlp(x), c64.mlp(torch.cat([x, o], 1))
        dv = float((v0 - v1).abs().max() / v0.abs().max().clamp(min=1.0))
        check(done and r.current_learning_iteration == 84274 and gap < 1e-9 and dv < 1e-13,
              f"{what}, H {H}: actor 87 -> {87 * H}, float64 parent-action gap {gap:.1e} (< 1e-9); critic {Dc}: relative |dV| {dv:.1e} "
              f"with random offsets; iteration {r.current_learning_iteration}")
        st = r.alg.optimizer.state_dict()["state"]
        if Dc == 130:
            vbar = cp["optimizer_state_dict"]["state"][9]["exp_avg_sq"][:, 117:]
            check(torch.equal(st[9]["exp_avg_sq"][:, 117:], vbar) and bool((st[9]["exp_avg"][:, 117:] == 0).all())
                  and torch.equal(st[9]["exp_avg_sq"][:, :117], ck["optimizer_state_dict"]["state"][9]["exp_avg_sq"]),
                  f"Adam of the critic's first layer: the parent's on 117 columns, m 0 / v = row mean {float(vbar.mean()):.2e} on the 13 new")
        for p in itertools.chain(r.alg.actor.parameters(), r.alg.critic.parameters()):
            p.grad = torch.randn_like(p) * 1e-3
        r.alg.optimizer.step()
        check(all(bool(torch.isfinite(p).all()) for p in itertools.chain(r.alg.actor.parameters(), r.alg.critic.parameters())),
              f"one Adam step on the loaded state runs (H {H}, critic {Dc}), parameters finite")
    print("        " + (logs[0][:260] if logs else ""))
    r = stub_runner(435, 130)
    try:
        HW.maybe_load_with_history(stub_env(5), r, str(mile))
        check(False, "the UNPADDED parent into a 130-input critic is refused")
    except AssertionError as e:
        check("critic" in str(e), f"the UNPADDED parent into a 130-input critic is refused: {str(e)[:110]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mile", default=str(MILE))
    ap.add_argument("--pad", default=str(PAD))
    a = ap.parse_args()
    S = install_stubs()
    section1(S)
    section2(S)
    section3(S)
    section4(S)
    section5(S)
    HW = load(SRC / "utils/history_warmstart.py", "_history_warmstart")
    section6(HW, Path(a.mile), Path(a.pad))
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
