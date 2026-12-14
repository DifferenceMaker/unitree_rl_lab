"""carry (2026-12-14) unit tests IN THE SIMULATOR: mdp/carry.py + robots/h1_2/carry_env_cfg.py, built from the carry1_box4 job through the
queue's own parser (queue_runner.parse_job_file: the same edit lines the queue hands train.py), Unitree-H1_2-LM7U, a few envs, no runner.

  M  math (no env): payload_link_props = the brute-force composite (link + point mass + sphere) about the new CoM, float64 to 1e-12; m = 0
     gives the link back bit for bit. unscore_floor_edge on a CPU AdrState (groups stick + payload, the rho rule, small buffers): the
     payload's LOW-side buffer never fills, its high side widens, the stick group is untouched (both sides decide).
  1  the default pose: default_joint_pos of the arms = the hold pose (shoulder / elbow pitch 0), every other joint = the parent's; the
     action offset = the default; right after a reset the arms of a trunk-reset env sit exactly at the default, those of a bank start
     within the bank's noise (0.03 rad); joint_deviation_arms = 0 and the arms' share of standing_pose's error = 0 there; the exported deploy.yaml differs from the
     parent's ONLY in the shoulder / elbow pitch entries of default_joint_pos and the action offset (0.4 / 0.3 -> 0).
  2  the payload, read back from PhysX: mass - m0 = the drawn mass, CoM = (m0 c0 + m p) / M, inertia = payload_link_props (get_inertias =
     the link-frame tensor about the CoM: logs/carry_scaffold_2026-12-14/diag_inertia.py matched it to the URDF's merged link to 3e-10),
     at w = 0 (m <= 2 kg) and w = 1 (m <= 4, the top corner exactly at 4 kg, the floor corner unscored); the offsets in 0.05..0.15; every
     other body's mass untouched; a zero payload writes the links back (inertia to float round-off: set_inertias re-diagonalises).
  3  the payload-blind feed-forward: at random arm poses with 3.0 / 1.5 kg at 0.12 / 0.07 m, the action term's _arm_gravity() (PhysX WITH
     the payload minus payload_gravity_torque) = PhysX's compensation with the payload REMOVED, same state.
  4  observations: policy 450 wide with the parent's six terms; critic 124 = the parent's 120 + (m_L, m_R) x 0.25 + (r_L, r_R) x 10 LAST;
     the mirror map swaps the two pairs.
  5  the cfg: add_hand_payload gone, reset order ... carry_payload, adr; ADR groups (stick, payload), the payload row [0, 2, 0, 4], the
     quantile rule; adr.write_group / live_values are the carry wrappers (the stick group's live values inside its bounds);
     upright_bonus std 0.08; the action class CarryArmFFJointPositionAction.

    ROBOT_ASSETS_DIR=<aspired-isaac-lab>/assets PYTHONPATH=<repo>/source/unitree_rl_lab \
        ~/miniconda3/envs/isaacsim/bin/python scripts/test_carry_terms.py [--job <carry1_box4.job>] [--num_envs 64] [--out <json>]
"""
import argparse
import json
import os
import sys
import tempfile

from isaaclab.app import AppLauncher

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASPIRED = os.path.expanduser("~/Projects/robot_projects/repos/aspired-isaac-lab")
JOB = os.path.join(REPO, "logs/carry_scaffold_2026-12-14/carry1_box4.job")
PARENT = os.path.join(ASPIRED, "milestone_checkpoints/sr1_stick_hist_adr_2026-12-08")
ap = argparse.ArgumentParser()
ap.add_argument("--job", default=JOB)
ap.add_argument("--num_envs", type=int, default=64)
ap.add_argument("--out", default=None)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

sys.path.insert(0, os.path.join(ASPIRED, "scripts/queue"))
import queue_runner as qr  # noqa: E402

JOBD = qr.parse_job_file(args.job, REPO)
fd, JSON = tempfile.mkstemp(suffix=".json", prefix="test_carry_")
with os.fdopen(fd, "w") as f:
    json.dump(JOBD["overrides"], f)
os.environ["QUEUE_JOB_JSON"] = JSON

import gymnasium as gym  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401
import torch  # noqa: E402
import yaml  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import unitree_rl_lab.tasks  # noqa: E402,F401
from unitree_rl_lab.tasks.locomotion import mdp  # noqa: E402
from unitree_rl_lab.tasks.locomotion.mdp import adr as ADR  # noqa: E402
from unitree_rl_lab.tasks.locomotion.mdp import carry as CA  # noqa: E402
from unitree_rl_lab.tasks.locomotion.mdp import symmetry as SYM  # noqa: E402
from unitree_rl_lab.tasks.locomotion.mdp.adr_state import AdrState  # noqa: E402
from unitree_rl_lab.tasks.locomotion.mdp.lm7j import ARM_FF_JOINTS, ArmGravityFFJointPositionAction  # noqa: E402
from unitree_rl_lab.utils.export_deploy_cfg import export_deploy_cfg  # noqa: E402

FAILS, RES = [], {}


def check(c, msg, **num):
    print(("[test_carry]  ok   " if c else "[test_carry]  FAIL ") + msg + ("  " + json.dumps(num) if num else ""), flush=True)
    RES[msg] = {"ok": bool(c), **num}
    if not c:
        FAILS.append(msg)


# ── M: math, no env ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_math():
    g = torch.Generator().manual_seed(0)
    n = 512
    m0 = 0.2 + torch.rand(n, 2, generator=g, dtype=torch.float64)
    c0 = 0.05 * torch.randn(n, 2, 3, generator=g, dtype=torch.float64)
    A = torch.randn(n, 2, 3, 3, generator=g, dtype=torch.float64) * 0.01
    I0 = A @ A.transpose(-1, -2) + 1e-4 * torch.eye(3, dtype=torch.float64)
    m = 4.0 * torch.rand(n, 2, generator=g, dtype=torch.float64)
    r = 0.05 + 0.1 * torch.rand(n, 2, generator=g, dtype=torch.float64)
    sr = 0.03
    M, c, I = CA.payload_link_props(m0, c0, I0, m, r, sr)
    p = torch.zeros_like(c0)
    p[..., 0] = r
    pa = CA._pa
    I_origin = I0 + m0[..., None, None] * pa(c0) + (0.4 * m * sr ** 2)[..., None, None] * torch.eye(3, dtype=torch.float64) + m[..., None, None] * pa(p)
    I_ref = I_origin - M[..., None, None] * pa(c)                                  # shift the whole about the origin to the new CoM
    c_ref = (m0[..., None] * c0 + m[..., None] * p) / (m0 + m)[..., None]
    check(float((M - m0 - m).abs().max()) < 1e-12 and float((c - c_ref).abs().max()) < 1e-12 and float((I - I_ref).abs().max()) < 1e-12,
          "M: payload_link_props = the brute-force composite (float64)", dI=float((I - I_ref).abs().max()), dc=float((c - c_ref).abs().max()))
    M0, c00, I00 = CA.payload_link_props(m0, c0, I0, torch.zeros_like(m), r, sr)
    check(torch.equal(M0, m0) and torch.equal(c00, c0) and torch.equal(I00, I0), "M: zero payload = the link's own values bit for bit")
    # the floor corner: a CPU AdrState with the payload row, the rho rule, small buffers
    table = {"stick": {"j": [1.0, 2.0, 0.5, 3.0]}, CA.PAYLOAD: {p_: [0.0, 2.0, 0.0, 4.0] for p_ in CA.MASS_PARAMS}}
    a = AdrState(("stick", CA.PAYLOAD), table, 4096, "cpu", n_buffer=16, nominal_window=64)
    ids = torch.arange(4096)
    lo_fill = []
    for _ in range(12):
        k, side = a.assign(4096)
        a.begin_episodes(ids, k, side, torch.ones(4096, dtype=torch.bool))
        CA.unscore_floor_edge(a, ids)
        a.end_episodes(ids, torch.ones(4096, dtype=torch.bool), torch.ones(4096))
        lo_fill.append(a.buf_n[2 * 1 + 0])
    dec = [(d[0], d[1]) for d in a.decisions]
    check(max(lo_fill) == 0 and ("payload", "lo") not in dec and ("payload", "hi") in dec and a.w[CA.PAYLOAD] > 0
          and ("stick", "lo") in dec and ("stick", "hi") in dec,
          "M: the payload's floor corner never votes; its top corner widens; the stick group decides on both sides",
          payload_w=a.w[CA.PAYLOAD], stick_w=a.w["stick"], payload_lo_fill_max=max(lo_fill),
          decisions={f"{x}:{y}": dec.count((x, y)) for x, y in set(dec)})


# ── the env ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def build():
    cfg = load_cfg_from_registry(JOBD["task"], "env_cfg_entry_point")
    cfg.scene.num_envs = args.num_envs
    cfg.seed = 1
    env = gym.make(JOBD["task"], cfg=cfg).unwrapped
    env.reset()
    return env


def arm_ids(r):
    return r.find_joints(list(ARM_FF_JOINTS))[0]


def test_default_pose(env, parent_env_yaml):
    r = env.scene["robot"]
    names = r.joint_names
    d = r.data.default_joint_pos[0]
    want = {"left_shoulder_pitch_joint": 0.0, "right_shoulder_pitch_joint": 0.0, "left_elbow_pitch_joint": 0.0, "right_elbow_pitch_joint": 0.0,
            "left_hip_pitch_joint": -0.3, "right_hip_pitch_joint": -0.3, "left_knee_joint": 0.6, "right_knee_joint": 0.6,
            "left_ankle_pitch_joint": -0.3, "right_ankle_pitch_joint": -0.3}
    bad = {n: float(d[names.index(n)]) for n, v in want.items() if abs(float(d[names.index(n)]) - v) > 1e-7}
    others = [n for n in names if n not in want]
    nz = {n: float(d[names.index(n)]) for n in others if abs(float(d[names.index(n)])) > 1e-7}
    check(not bad and not nz, "1: default_joint_pos = the hold pose (arms all 0) + the parent's legs", wrong=bad, nonzero_other=nz)
    t = env.action_manager.get_term("JointPositionAction")
    off = t._offset[0] if torch.is_tensor(t._offset) else None
    check(off is not None and torch.allclose(off, r.data.default_joint_pos[0, t._joint_ids]), "1: action offset = default_joint_pos")
    a = arm_ids(r)
    e = (r.data.joint_pos[:, a] - r.data.default_joint_pos[:, a]).abs().max(dim=1).values
    bank = env._lm7h_hold > 0
    check(bool((~bank).any()) and bool(bank.any()) and float(e[~bank].max()) < 1e-5 and float(e[bank].max()) <= 0.03 + 1e-5,
          "1: after reset the arms sit at the default (trunk reset exact, bank start within 0.03 rad)",
          n_bank=int(bank.sum()), trunk_max=float(e[~bank].max()) if bool((~bank).any()) else None,
          bank_max=float(e[bank].max()) if bool(bank.any()) else None)
    legs = r.find_joints([".*_hip_pitch_joint", ".*_knee_joint"])[0]
    dl = (r.data.joint_pos[:, legs] - r.data.default_joint_pos[:, legs]).abs().max(dim=1).values
    check(bool(bank.any()) and float(dl[bank].min()) > 1e-4, "1: the bank starts did take their legs from the bank",
          bank_leg_dev_min=float(dl[bank].min()) if bool(bank.any()) else None)
    jd = env.reward_manager.get_term_cfg("joint_deviation_arms")
    v = jd.func(env, **jd.params)
    sp = env.reward_manager.get_term_cfg("standing_pose")
    k_sp = sp.func(env, **sp.params)                        # all joints of the asset, the Inspire fingers included (the parent's term)
    err_arm = torch.sum(torch.square(r.data.joint_pos[:, a] - r.data.default_joint_pos[:, a]), dim=-1)
    err_all = torch.sum(torch.square(r.data.joint_pos - r.data.default_joint_pos), dim=-1)
    check(float(v[~bank].abs().max()) < 1e-4 and float(err_arm[~bank].max()) < 1e-10,
          "1: joint_deviation_arms = 0 and the arms add 0 to standing_pose's error at the hold pose (trunk reset)",
          jd_max=float(v[~bank].abs().max()), arm_err_max=float(err_arm[~bank].max()),
          standing_pose_trunk=float(k_sp[~bank].min()), all_joint_err_trunk=float(err_all[~bank].max()),
          note="standing_pose < 1 at a trunk reset = the 12 Inspire finger joints (not the arms), unchanged from the parent")
    with tempfile.TemporaryDirectory() as td:
        export_deploy_cfg(env, td)
        new = yaml.unsafe_load(open(os.path.join(td, "params", "deploy.yaml")))
    old = yaml.unsafe_load(open(os.path.join(PARENT, "params", "deploy.yaml")))
    diffs = []

    def walk(o, n, path):                                    # every leaf that differs, by its path
        if isinstance(o, dict) and isinstance(n, dict):
            for k in list(o) + [k for k in n if k not in o]:
                walk(o.get(k, "<absent>"), n.get(k, "<absent>"), f"{path}.{k}")
        elif isinstance(o, (list, tuple)) and isinstance(n, (list, tuple)) and len(o) == len(n):
            for i, (x, y) in enumerate(zip(o, n)):
                walk(x, y, f"{path}[{i}]")
        elif o != n and not (isinstance(o, float) and isinstance(n, float) and abs(o - n) < 1e-9):
            diffs.append((path, o, n))

    walk(old, new, "deploy")
    sdk = set(env.cfg.scene.robot.joint_sdk_names)
    dep = [nm for nm in r.data.joint_names if nm in sdk]
    hold = {"left_elbow_pitch_joint", "left_shoulder_pitch_joint", "right_elbow_pitch_joint", "right_shoulder_pitch_joint"}
    want = {f"deploy.{k}[{dep.index(j)}]" for k in ("default_joint_pos", "actions.JointPositionAction.offset") for j in hold}
    got = {d[0] for d in diffs}
    check(got == want and all(d[2] == 0.0 for d in diffs),
          "1: exported deploy.yaml vs the parent's: ONLY the 4 shoulder / elbow pitch entries of default_joint_pos + the action offset (-> 0)",
          diffs=[[p_, o_, n_] for p_, o_, n_ in diffs][:20], n_diffs=len(diffs))


def test_payload(env):
    r = env.scene["robot"]
    a = env.adr
    s = CA.carry_state(env)
    C = s.cache
    ids = torch.arange(env.num_envs, device=env.device)

    def readback(tag, mmax, scored):
        v = r.root_physx_view
        ml, cl, Il = v.get_masses().double(), v.get_coms().double(), v.get_inertias().double()
        b = C["b"]
        m = s.mass.double().cpu()
        rr = s.offset.double().cpu()
        M, c, I = CA.payload_link_props(C["m0"].double(), C["c0"].double(), C["I0"].double(), m, rr, float(CA._settings(env)["sphere_r"]))
        dm = float((ml[:, b] - M).abs().max())
        dc = float((cl[:, b, :3] - c).abs().max())
        dI = float((Il[:, b].reshape(-1, 2, 3, 3) - I).abs().max())
        rest = [i for i in range(r.num_bodies) if i not in b]
        d_other = float((ml[:, rest] - C["masses"][:, rest].double()).abs().max())          # the masses after the startup events
        d_dflt = float((ml[:, rest] - r.data.default_mass[:, rest].cpu().double()).abs().max())  # vs the asset's (startup DR shows here)
        dquat = float((v.get_coms()[:, b, 3:] - C["coms"][:, b, 3:]).abs().max())   # set_inertias re-diagonalises: the CoM frame turns
        gi = a.groups.index(CA.PAYLOAD)
        hi = (a.env_group == gi) & (a.env_side == 1)
        lo = (a.env_group == gi) & (a.env_side == 0)
        top = float(a.bounds(CA.PAYLOAD)[1][0])
        hi_ok = bool((s.mass[hi] == top).all() and (a.env_valid[hi].all() or not scored)) if bool(hi.any()) else None
        lo_ok = bool((s.mass[lo] == 0).all() and (~a.env_valid[lo]).all()) if bool(lo.any()) else None
        check(dm < 1e-5 and dc < 1e-6 and dI < 1e-7 and d_other == 0.0 and float(m.max()) <= mmax + 1e-6
              and float(m.min()) >= 0.0 and float(rr.min()) >= 0.05 and float(rr.max()) <= 0.15 and hi_ok is not False and lo_ok is not False,
              f"2: {tag}: PhysX holds the drawn payload (mass, CoM, inertia); other bodies untouched; top corner at M, floor corner unscored",
              max_dmass=dm, max_dcom=dc, max_dinertia=dI, com_frame_quat_turn=dquat, other_bodies_dmass=d_other, other_vs_asset_default=d_dflt, mass_max=float(m.max()),
              mass_mean=float(m.mean()), offset_range=[float(rr.min()), float(rr.max())], n_top=int(hi.sum()), n_floor=int(lo.sum()),
              top=top, example_env0={"mass": s.mass[0].tolist(), "offset": s.offset[0].tolist(),
                                     "com_live": cl[0, b, :3].tolist(), "m_live": ml[0, b].tolist()})

    readback("w 0 (initial reset, unscored)", 2.0, False)
    p = env.event_manager.get_term_cfg("adr").params
    a.w[CA.PAYLOAD] = 1.0
    env.episode_length_buf[:] = 5                         # a scored redraw (valid episodes): the floor corner must be unscored by the writer
    ADR.adr_reset(env, None, **p)
    env.episode_length_buf[:] = 0
    readback("w 1 (a scored redraw at the widest)", 4.0, True)
    check(float(s.mass.max()) > 3.0, "2: at w 1 the draws reach above 3 kg", mass_max=float(s.mass.max()))
    a.env_group[:] = -1
    CA.write_payload(env, a, ids, torch.zeros(env.num_envs, 2, device=env.device))
    v = r.root_physx_view
    b = C["b"]
    z = {"dmass": float((v.get_masses()[:, b] - C["m0"]).abs().max()), "dcom": float((v.get_coms()[:, b, :3] - C["c0"]).abs().max()),
         "dinertia": float((v.get_inertias()[:, b].reshape(-1, 2, 3, 3) - C["I0"]).abs().max())}
    check(z["dmass"] == 0.0 and z["dcom"] == 0.0 and z["dinertia"] < 1e-8,
          "2: a zero payload writes the two links back (mass, CoM exact; inertia to float round-off: PhysX re-diagonalises it)", **z)
    a.w[CA.PAYLOAD] = 0.0


def test_ff(env):
    r = env.scene["robot"]
    a = env.adr
    s = CA.carry_state(env)
    t = env.action_manager.get_term("JointPositionAction")
    check(type(t) is CA.CarryArmFFJointPositionAction, "3: the action term is CarryArmFFJointPositionAction", cls=type(t).__name__)
    N = env.num_envs
    h = N // 2
    ids = torch.arange(N, device=env.device)
    g = torch.Generator(device="cpu").manual_seed(3)
    parent_ff = super(CA.CarryArmFFJointPositionAction, t)._arm_gravity          # lm7l / lm7j: PhysX's compensation, live masses
    # envs [0, h) carry 3.0 / 1.5 kg at 0.12 / 0.07 m, envs [h, N) nothing; one physics step applies the masses; then every pair (i, i + h)
    # is put in the SAME state (joints + root orientation, zero velocity) -> PhysX's compensation of env i + h = the arm without the box
    s.offset[:] = torch.tensor([0.12, 0.07], device=env.device)
    a.env_group[:] = -1
    load = torch.zeros(N, 2, device=env.device)
    load[:h] = torch.tensor([3.0, 1.5], device=env.device)
    CA.write_payload(env, a, ids, load)
    env.sim.step(render=False)
    env.scene.update(env.physics_dt)
    aj = arm_ids(r)
    worst = {"blind_vs_removed": 0.0, "physx_diff_vs_analytic": 0.0, "tp_max": 0.0}
    for trial in range(3):
        q = r.data.default_joint_pos.clone()
        q[:, aj] += (torch.rand(N, len(aj), generator=g) * 1.2 - 0.6).to(env.device) * (trial > 0)
        lim = r.data.soft_joint_pos_limits
        q = q.clamp(lim[..., 0], lim[..., 1])
        q[h:2 * h] = q[:h]
        pose = r.data.root_link_pose_w.clone()
        pose[h:2 * h, 3:] = pose[:h, 3:]
        r.write_root_pose_to_sim(pose)
        r.write_root_velocity_to_sim(torch.zeros(N, 6, device=env.device))
        r.write_joint_state_to_sim(q, torch.zeros_like(q))
        env.sim.forward()
        env.scene.update(env.physics_dt)
        blind = t._arm_gravity()[:h]
        g_all = parent_ff()
        with_p, without = g_all[:h], g_all[h:2 * h]
        tp = t.payload_torque()[:h]
        worst["blind_vs_removed"] = max(worst["blind_vs_removed"], float((blind - without).abs().max()))
        worst["physx_diff_vs_analytic"] = max(worst["physx_diff_vs_analytic"], float(((with_p - without) - tp).abs().max()))
        worst["tp_max"] = max(worst["tp_max"], float(tp.abs().max()))
        if trial == 0:
            names = [r.joint_names[i] for i in t._ff_ids]
            worst["hold_pose_env0_with_without_payload_Nm"] = {n: [round(float(with_p[0, k]), 3), round(float(without[0, k]), 3), round(float(tp[0, k]), 3)]
                                                               for k, n in enumerate(names) if "pitch" in n}
    CA.write_payload(env, a, ids, torch.zeros(N, 2, device=env.device))
    check(worst["blind_vs_removed"] < 2e-3 and worst["physx_diff_vs_analytic"] < 2e-3 and worst["tp_max"] > 1.0,
          "3: payload-blind ff = PhysX's compensation without the payload; PhysX's payload share = m g (z x (p - o))_z (3 states incl. random arm poses)",
          **worst)


def test_obs(env, parent_env_yaml):
    om = env.observation_manager
    pol = list(om.active_terms["policy"])
    cri = list(om.active_terms["critic"])
    dims = {g: int(sum(int(torch.tensor(d).prod()) for d in om.group_obs_term_dim[g])) for g in ("policy", "critic")}
    obs = om.compute()
    s = CA.carry_state(env)
    want = torch.cat([s.mass * 0.25, s.offset * 10.0], dim=1)
    tail = obs["critic"][:, -4:]
    pterms = [k for k, v in parent_env_yaml["observations"]["policy"].items() if isinstance(v, dict) and "func" in v]
    cterms = [k for k, v in parent_env_yaml["observations"]["critic"].items() if isinstance(v, dict) and "func" in v]
    check(pol == pterms and dims["policy"] == 450, "4: policy = the parent's six terms, 450 inputs", policy=pol, width=dims["policy"])
    check(cri == cterms + ["carry_payload_mass", "carry_payload_offset"] and dims["critic"] == 124 and float((tail - want).abs().max()) < 1e-6,
          "4: critic = the parent's 120 + payload mass x0.25 / offset x10 LAST (124)", critic=cri[-3:], width=dims["critic"],
          tail_err=float((tail - want).abs().max()), tail_env0=tail[0].tolist())
    SYM._cache.clear()
    perm, sign = SYM._build(env)["critic"]
    check(perm[-4:].tolist() == [121, 120, 123, 122] and sign[-4:].tolist() == [1.0, 1.0, 1.0, 1.0] and perm[:120].max() < 120,
          "4: the mirror map swaps the two (left, right) payload pairs", perm_tail=perm[-4:].tolist())


def test_cfg(env):
    em = env.event_manager
    reset = list(em.active_terms["reset"])
    p = em.get_term_cfg("adr").params
    tb = p["table"][CA.PAYLOAD]
    check("add_hand_payload" not in reset and reset[-2:] == ["carry_payload", "adr"], "5: add_hand_payload gone; reset order ends carry_payload, adr",
          reset_tail=reset[-4:])
    check(list(p["groups"]) == ["stick", "payload"] and all(list(tb[k]) == [0.0, 2.0, 0.0, 4.0] for k in CA.MASS_PARAMS)
          and env.adr.rule == "quantile" and env.adr.t_hi == 0.9 and env.adr.groups == ("stick", "payload"),
          "5: ADR groups (stick, payload), payload row [0, 2, 0, 4] kg, quantile rule, 90 % gate", settings=p["settings"],
          rule=env.adr.rule, t_hi=env.adr.t_hi, n_buffer=env.adr.n_buffer, p_boundary=env.adr.p_boundary)
    check(hasattr(ADR.write_group, "__wrapped__") and hasattr(ADR.live_values, "__wrapped__"), "5: adr.write_group / live_values = the carry wrappers")
    a = env.adr
    ids = torch.arange(env.num_envs, device=env.device)
    lo, hi = a.bounds("stick")
    live = ADR.live_values(env, a, "stick", ids)
    tol = 1e-5 * torch.maximum(lo.abs(), torch.ones_like(lo))
    check(bool(((live >= lo - tol) & (live <= hi + tol)).all()), "5: the stick group still writes through the wrapper (live friction in bounds)")
    check(float(env.reward_manager.get_term_cfg("upright_bonus").params["std"]) == 0.08, "5: upright_bonus std 0.08")
    rb = em.get_term_cfg("reset_pose_bank")
    check(rb.func is CA.reset_from_pose_bank_hold_arms_default and rb.params["bank"] == "balance_p16c_sw_enc01_2026-10-22_ff_2026-12-08.pt",
          "5: the bank reset = the arms-at-default wrapper on the parent's bank", bank=rb.params["bank"])


def main():
    test_math()
    parent_env_yaml = yaml.unsafe_load(open(os.path.join(PARENT, "params", "env.yaml")))
    env = build()
    test_cfg(env)
    test_default_pose(env, parent_env_yaml)
    test_obs(env, parent_env_yaml)
    test_payload(env)
    test_ff(env)
    finite = all(bool(torch.isfinite(v).all()) for v in env.observation_manager.compute().values())
    check(finite, "the observations are finite after the tests")
    out = {"job": args.job, "edit_raw": JOBD["overrides"]["edit_raw"], "num_envs": args.num_envs, "fails": FAILS, "results": RES}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1, default=str)
    print(f"[test_carry] {'ALL PASS' if not FAILS else 'FAIL: ' + '; '.join(FAILS)} ({len(RES)} checks)", flush=True)
    os.unlink(JSON)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
