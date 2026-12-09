"""smoke of the fitted-plant option in the REAL task (2026-12-09): Unitree-H1_2-LM7U built by the row's own edit line (study_s8_sr with
s8_t41's levers, dr_gain / dr_delay / dr_com / dr_misc 0, stick friction centred per side, history 5, ADR with adr_plant=<plant>), <= 64
envs, zero actions, episodes forced short (--episode_s) so every env is redrawn a few times. No runner, no training, no logger, no wandb.
After the initial reset and after every step with resets, the resetting envs are read back FROM THE SIMULATOR AND THE ACTUATORS (not from
the ADR state) and every mapped quantity is compared with the band fitted_plants.bands(<plant>) gives, per joint and per side:
  gain       actuator stiffness AND damping of the 12 leg joints / their default (the same g on both), absolute kp shown
  delay      S8PlantActuator.delay_steps x dt of EVERY actuator group (one value per env, the same in all groups)
  com, mass  PhysX torso_link CoM (absolute, link frame) and mass / inertia; the Isaac base = the MuJoCo body's (fitted_plants.MJ_BASE)
  armature   PhysX armature of the 12 leg joints (absolute; the base = MJ_BASE's)
  IMU        the mount buffer AND the policy's gravity term against an independent R = Rx(roll) Ry(pitch): g_rep = R^T g_true
  friction   PhysX joint friction (dynamic) of the 13 leg + torso joints per side: the gantry's centre, untouched by the plant
plus: the non-leg joints' gains / armature at their defaults, the effort limits = MJ_BASE's, every read-back inside its band, the band ends
reached by the ADR boundary envs, the mean near the centre, no non-finite state. One compact table per run.

    ROBOT_ASSETS_DIR=<aspired-isaac-lab>/assets PYTHONPATH=<checkout>/source/unitree_rl_lab \\
        python scripts/adr/smoke_fitted_plant.py --plant g3 [--stick gene] [--num_envs 64 --steps 300 --episode_s 1.0]
  --stick adr   (default) friction = the ADR stick group, centre "side", x0.9 .. 1.1 (the five-group ADR row)
  --stick gene  friction = the stick gene's fixed band, centre "side", x0.7 .. 1.3 drawn at startup (sr1_stick_side's), ADR over gain /
                delay / com / misc only
"""
import argparse
import json
import os
import sys
import tempfile

from isaaclab.app import AppLauncher

S8_T41 = ('walk_nominal_y=0.1107, width_target=0.317, width_std=0.0505, near_walk=0.24, lin_cref=0.1099, ang_cref=0.0878, lin_l1_w=-1.1708, '
          'pose_legs_w=2.5747, torso_dev_w=-1.8805, stance_anchor="hold", dr_gain=0, dr_fric=0.07, dr_delay=0, dr_com=0, dr_enc_ankle=0.55, '
          'dr_misc=0, stop_place_w=46.0521, feet_step_price_w=-3.4692, vy_roll_w=-0.9802, yaw_l1_w=-35.0771, stand_roll_w=-0.5, '
          'enc_ap_top=0.0323, enc_floor=0.0232')          # sr1_stick_hist_adr5's line: s8_t41's overrides.json, the four ADR groups' scales 0
GENE = '__import__("unitree_rl_lab.tasks.locomotion.robots.h1_2.sr_env_cfg", fromlist=["x"]).study_s8_sr'
BANK = 'self.events.reset_pose_bank.params.__setitem__("bank", "balance_p16c_sw_enc01_2026-10-22_ff_2026-12-08.pt")'
ap = argparse.ArgumentParser()
ap.add_argument("--plant", required=True, choices=("n3best", "g3", "span"))
ap.add_argument("--stick", default="adr", choices=("adr", "gene"))
ap.add_argument("--num_envs", type=int, default=64)
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--episode_s", type=float, default=1.0)
ap.add_argument("--out", default=None, help="a scratch directory for the job json and the result json (default: a temp dir)")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
assert args.num_envs <= 64, "the smoke runs <= 64 envs"
app = AppLauncher(args).app

groups = '' if args.stick == "adr" else ', adr_groups=("gain", "delay", "com", "misc")'
EDIT = f'{GENE}(self, {S8_T41}, stick=True, stick_centre="side", history_length=5, adr=True{groups}, adr_plant="{args.plant}")'
out_dir = args.out or tempfile.mkdtemp(prefix="fitted_plant_smoke_")
os.makedirs(out_dir, exist_ok=True)
fd, job = tempfile.mkstemp(suffix=".json", prefix="fitted_plant_smoke_", dir=out_dir)
with os.fdopen(fd, "w") as f:
    json.dump({"job": "fitted_plant_smoke", "edit_raw": [EDIT, BANK]}, f)
os.environ["QUEUE_JOB_JSON"] = job

import gymnasium as gym  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401
import torch  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import unitree_rl_lab  # noqa: E402
import unitree_rl_lab.tasks  # noqa: E402,F401
from unitree_rl_lab.tasks.locomotion import mdp  # noqa: E402
from unitree_rl_lab.tasks.locomotion.mdp import s8 as S8  # noqa: E402
from unitree_rl_lab.tasks.locomotion.robots.h1_2 import fitted_plants as FP  # noqa: E402
from unitree_rl_lab.tasks.locomotion.robots.h1_2 import stick_ranges as RS  # noqa: E402

TASK = "Unitree-H1_2-LM7U"
FAILS = []
LEG = ("hip_yaw", "hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll")
GAIN_KEY = {"hip_yaw": "gain_hip", "hip_pitch": "gain_hip", "hip_roll": "gain_hip", "knee": "gain_knee", "ankle_pitch": "gain_ankle",
            "ankle_roll": "gain_ankle"}


def check(c, msg):
    print(("[smoke]  ok  " if c else "[smoke]  FAIL ") + msg, flush=True)
    if not c:
        FAILS.append(msg)


class Acc:
    """per named quantity: every read value (CPU float64), to give min / mean / max and the band checks at the end"""

    def __init__(self):
        self.v = {}

    def add(self, name, x):
        self.v.setdefault(name, []).append(x.detach().double().reshape(-1).cpu())

    def get(self, name):
        return torch.cat(self.v[name])


def read(base, ids, acc: Acc, imu_err: list):
    """the resetting envs' live plant, from the actuators / PhysX / the mount buffer"""
    r = base.scene["robot"]
    ic = ids.cpu()
    acts = list(r.actuators.values())
    kp = torch.zeros(len(ids), r.num_joints, device=base.device)
    kd = torch.zeros_like(kp)
    for act in acts:
        c = S8._act_cols(act, base.device)
        kp[:, c] = act.stiffness[ids]
        kd[:, c] = act.damping[ids]
    kp0, kd0 = r.data.default_joint_stiffness[ids], r.data.default_joint_damping[ids]
    arm = r.root_physx_view.get_dof_armatures()[ic]
    fric = r.root_physx_view.get_dof_friction_properties()[ic]
    for side in ("left", "right"):
        for j in LEG:
            jid = r.find_joints(f"^{side}_{j}_joint$")[0][0]
            acc.add(f"kp {side} {j}", kp[:, jid])
            acc.add(f"g {side} {j}", kp[:, jid] / kp0[:, jid])
            acc.add(f"g_kd_minus_kp {side} {j}", (kd[:, jid] / kd0[:, jid] - kp[:, jid] / kp0[:, jid]).abs())
            acc.add(f"arm {side} {j}", arm[:, jid])
            acc.add(f"fric {side} {j}", fric[:, jid, 1])
    tj = r.find_joints("^torso_joint$")[0][0]
    acc.add("fric torso", fric[:, tj, 1])
    legs = r.find_joints(".*_(hip_.*|knee|ankle_.*)_joint")[0]
    rest = [j for j in range(r.num_joints) if j not in legs]
    acc.add("rest_gain_err", ((kp[:, rest] - kp0[:, rest]).abs().max(dim=1).values + (kd[:, rest] - kd0[:, rest]).abs().max(dim=1).values))
    acc.add("rest_arm_err", (arm[:, rest] - r.data.default_joint_armature[ids][:, rest].cpu()).abs().max(dim=1).values)
    d = torch.stack([a.delay_steps[ids] for a in S8._plant_actuators(r)], dim=1)               # (n, groups)
    acc.add("delay_ms", d[:, 0] * base.physics_dt * 1e3)
    acc.add("delay_spread", d.max(dim=1).values - d.min(dim=1).values)
    acc.add("delay_groups", torch.full((len(ids),), float(d.shape[1])))
    b = r.find_bodies("^torso_link$")[0][0]
    com = r.root_physx_view.get_coms()[ic, b, :3]
    for i, k in enumerate(("com_x", "com_y", "com_z")):
        acc.add(k, com[:, i])
    m = r.root_physx_view.get_masses()[ic, b]
    acc.add("mass_kg", m)
    acc.add("mass", m / r.data.default_mass[ic, b].cpu())
    inert = r.root_physx_view.get_inertias()[ic, b]
    acc.add("inertia_vs_mass", (inert / r.data.default_inertia[ic, b].cpu() - (m / r.data.default_mass[ic, b].cpu()).unsqueeze(1)).abs().max(dim=1).values)
    rp = S8.imu_mount_buffer(base)[ids]
    acc.add("imu_roll", rp[:, 0])
    acc.add("imu_pitch", rp[:, 1])
    # the policy's gravity term against an independent mount rotation R = Rx(roll) Ry(pitch): g_rep = R^T g_true
    cr, sr, cp, sp = torch.cos(rp[:, 0]), torch.sin(rp[:, 0]), torch.cos(rp[:, 1]), torch.sin(rp[:, 1])
    one, zero = torch.ones_like(cr), torch.zeros_like(cr)
    Rx = torch.stack([one, zero, zero, zero, cr, -sr, zero, sr, cr], 1).view(-1, 3, 3)
    Ry = torch.stack([cp, zero, sp, zero, one, zero, -sp, zero, cp], 1).view(-1, 3, 3)
    g_true = r.data.projected_gravity_b[ids]
    want = torch.einsum("nji,nj->ni", Rx @ Ry, g_true)
    got = mdp.projected_gravity_imu_mount_env(base)[ids]
    imu_err.append(float((got - want).abs().max()))


def row(name, plant, expect, x, lo, hi, fmt="{:.5g}"):
    f = lambda v: fmt.format(v)
    print(f"  {name:<22} {plant:<20} {expect:<34} {f(float(x.min()))} / {f(float(x.mean()))} / {f(float(x.max()))}", flush=True)


def main():
    print(f"[smoke] unitree_rl_lab from {list(unitree_rl_lab.__path__)}; plant {args.plant}, friction {args.stick}", flush=True)
    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    cfg.scene.num_envs = args.num_envs
    cfg.seed = 1
    cfg.episode_length_s = float(args.episode_s)
    env = gym.make(TASK, cfg=cfg)
    base = env.unwrapped
    env.reset()
    r = base.scene["robot"]
    a = base.adr
    check(set(FP.GROUPS) <= set(a.groups) and base.event_manager.get_term_cfg("adr").params["plant"] == FP.provenance(args.plant),
          f"env.adr over {a.groups} at widths {a.w}; events.adr.params.plant = {FP.provenance(args.plant)}")
    # the Isaac base = the MuJoCo body the fits scale / shift
    b = r.find_bodies("^torso_link$")[0][0]
    com0 = a.cache["com0"][0].double()
    m0 = float(r.data.default_mass[0, b])
    arm0 = {j: float(r.data.default_joint_armature[0, r.find_joints(f"^left_{j}_joint$")[0][0]]) for j in LEG}
    eff = {}
    for act in r.actuators.values():
        for k, jn in enumerate(act.joint_names):
            eff[jn] = float(act.effort_limit[0, k])
    eff_txt = ", ".join(f"{eff['left_' + j + '_joint']:g}" for j in LEG)
    check(abs(m0 - FP.MJ_BASE["torso_mass"]) < 1e-4 and float((com0 - torch.tensor(FP.MJ_BASE["torso_com"], dtype=torch.float64)).abs().max()) < 1e-6
          and all(abs(arm0[j] - FP.MJ_BASE["armature"][j]) < 1e-7 for j in LEG)
          and all(eff[f"{s}_{j}_joint"] == FP.MJ_BASE["effort"][j] for s in ("left", "right") for j in LEG),
          f"Isaac base = MuJoCo base (MJ_BASE): torso_link {m0:.5f} kg (MJCF {FP.MJ_BASE['torso_mass']}), startup CoM "
          f"({', '.join(f'{v:.6f}' for v in com0.tolist())}) (MJCF {FP.MJ_BASE['torso_com']}), leg armature "
          f"{', '.join(f'{arm0[j]:.6g}' for j in LEG)}, effort limits {eff_txt} Nm")
    acc, imu_err = Acc(), []
    every = torch.arange(base.num_envs, device=base.device)
    read(base, every, acc, imu_err)                                   # the initial draw
    act0 = torch.zeros(base.num_envs, base.action_manager.total_action_dim, device=base.device)
    bad, resets = 0, 0
    for _ in range(args.steps):
        obs, rew, term, trunc, extras = env.step(act0)
        bad += int(not torch.isfinite(r.data.joint_pos).all()) + int(not torch.isfinite(obs["policy"]).all())
        just = (base.episode_length_buf == 0).nonzero().flatten()
        if len(just):
            resets += len(just)
            read(base, just, acc, imu_err)
    n = base.num_envs + resets
    print(f"[smoke] {args.steps} steps, {resets} env resets: {n} draws read back per quantity", flush=True)
    check(bad == 0, f"no non-finite joint state / policy observation in {args.steps} steps")

    B = FP.bands(args.plant)
    vals = (lambda k: "/".join(f"{FP.PLANTS[p]['values'][k]:.5g}" for p in (FP.PLANTS if args.plant == FP.SPAN else (args.plant,))))
    res = {}

    def judge(name, x, lo, hi, edges=True):
        tol = 1e-5 * max(1.0, abs(lo), abs(hi))
        inside = float(x.min()) >= lo - tol and float(x.max()) <= hi + tol
        ends = abs(float(x.min()) - lo) <= tol and abs(float(x.max()) - hi) <= tol
        centred = abs(float(x.mean()) - 0.5 * (lo + hi)) <= 0.25 * 0.5 * (hi - lo) + tol
        res[name] = dict(lo=lo, hi=hi, min=float(x.min()), mean=float(x.mean()), max=float(x.max()), inside=inside, ends=ends, centred=centred)
        return inside and (ends or not edges) and centred

    print(f"[smoke] plant {args.plant}: parameter | plant value | expected Isaac value (band) | read-back min / mean / max over {n} draws", flush=True)
    ok_gain = True
    for side in ("left", "right"):
        for j in LEG:
            k = GAIN_KEY[j]
            lo, hi = B[k]
            kp0 = float(r.data.default_joint_stiffness[0, r.find_joints(f"^{side}_{j}_joint$")[0][0]])
            g = acc.get(f"g {side} {j}")
            ok_gain &= judge(f"gain {side} {j}", g, lo, hi) and float(acc.get(f"g_kd_minus_kp {side} {j}").max()) < 1e-6
            row(f"gain {side[0].upper()} {j}", f"{k} {vals(k)}", f"x{lo:.4f}..{hi:.4f} = kp {kp0 * lo:.1f}..{kp0 * hi:.1f}",
                acc.get(f"kp {side} {j}"), kp0 * lo, kp0 * hi, "{:.2f}")
    check(ok_gain, "gain: kp / kp0 of all 12 leg joints inside their group's band, both ends reached by boundary envs, mean near the centre; "
          f"kd / kd0 = kp / kp0 (max |diff| {max(float(acc.get(f'g_kd_minus_kp {s} {j}').max()) for s in ('left', 'right') for j in LEG):.1e})")
    lo, hi = B["delay_ms"]
    d = acc.get("delay_ms")
    ok = judge("delay", d, lo, hi) and float(acc.get("delay_spread").max()) == 0.0
    rig = "/".join(f"{FP.rig_delay_ms(FP.PLANTS[p]['values']['delay_ms']):g}" for p in (FP.PLANTS if args.plant == FP.SPAN else (args.plant,)))
    row("delay (ms)", f"delay_ms {vals('delay_ms')}", f"rig ran {rig} ms -> {lo:g}..{hi:g} ms = {lo / 5:g}..{hi / 5:g} steps", d, lo, hi, "{:.3f}")
    check(ok, f"delay: every S8PlantActuator group ({int(acc.get('delay_groups')[0])} groups) holds the same d per env, inside {lo:g}..{hi:g} ms")
    c0 = FP.MJ_BASE["torso_com"]
    ok = True
    for k, i in (("com_x", 0), ("com_y", 1)):
        lo, hi = B[k]
        x = acc.get(k)
        ok &= judge(k, x - c0[i], lo, hi)
        row(f"torso CoM {k[-1]} (m)", f"{k} {vals(k)}", f"MJCF {c0[i]:+.6f} + {lo:+.5f}..{hi:+.5f}", x, c0[i] + lo, c0[i] + hi, "{:+.6f}")
    z = acc.get("com_z")
    ok &= float((z - c0[2]).abs().max()) < 1e-6
    row("torso CoM z (m)", "-", f"MJCF {c0[2]:.6f} (unchanged)", z, c0[2], c0[2], "{:.6f}")
    lo, hi = B["mass_torso"]
    ok &= judge("mass", acc.get("mass"), lo, hi) and float(acc.get("inertia_vs_mass").max()) < 1e-5
    row("torso mass (kg)", f"mass_torso {vals('mass_torso')}", f"{FP.MJ_BASE['torso_mass']} x {lo:.4f}..{hi:.4f}", acc.get("mass_kg"),
        FP.MJ_BASE["torso_mass"] * lo, FP.MJ_BASE["torso_mass"] * hi, "{:.4f}")
    check(ok, "torso_link: CoM x / y (from the MJCF base) inside the band, z unchanged, mass inside, inertia scaled with the mass (max |diff| "
          f"{float(acc.get('inertia_vs_mass').max()):.1e})")
    lo, hi = B["arm_scale"]
    ok = True
    for side in ("left", "right"):
        for j in LEG:
            x = acc.get(f"arm {side} {j}")
            a0 = FP.MJ_BASE["armature"][j]
            ok &= judge(f"armature {side} {j}", x / a0, lo, hi)
            row(f"armature {side[0].upper()} {j}", f"arm_scale {vals('arm_scale')}", f"MJCF {a0:.6g} x {lo:.4f}..{hi:.4f}", x, a0 * lo, a0 * hi, "{:.6g}")
    check(ok, "armature: PhysX armature / the MJCF base of all 12 leg joints inside the band, ends reached, mean near the centre")
    ok = True
    for k in ("imu_roll", "imu_pitch"):
        lo, hi = B[k]
        ok &= judge(k, acc.get(k), lo, hi)
        row(f"{k} (rad)", f"{k} {vals(k)}", f"{lo:+.5f}..{hi:+.5f}", acc.get(k), lo, hi, "{:+.5f}")
    check(ok and max(imu_err) < 1e-6, f"IMU mount inside the band; the policy's gravity term = (Rx(roll) Ry(pitch))^T g_true (max |diff| {max(imu_err):.1e})")
    band = (0.9, 1.1) if args.stick == "adr" else RS.BAND
    ok = True
    for side in ("left", "right"):
        for j in LEG:
            F = RS.MEASURED[f"{side}_{j}_joint"]
            x = acc.get(f"fric {side} {j}")
            ok &= judge(f"friction {side} {j}", x, F * band[0], F * band[1], edges=args.stick == "adr")
            row(f"friction {side[0].upper()} {j}", f"gantry {F:g} Nm", f"x{band[0]:g}..{band[1]:g} = {F * band[0]:.3f}..{F * band[1]:.3f}", x,
                F * band[0], F * band[1], "{:.3f}")
    F = RS.MEASURED["torso_joint"]
    ok &= judge("friction torso", acc.get("fric torso"), F * band[0], F * band[1], edges=args.stick == "adr")
    row("friction torso", f"gantry {F:g} Nm", f"x{band[0]:g}..{band[1]:g}", acc.get("fric torso"), F * band[0], F * band[1], "{:.3f}")
    check(ok, f"friction per joint and side on the gantry's OWN side value x{band[0]:g}..{band[1]:g} ({args.stick}), not the plant's")
    check(float(acc.get("rest_gain_err").max()) < 1e-6 and float(acc.get("rest_arm_err").max()) < 1e-9,
          "the torso / arm / hand joints keep their default kp, kd and armature (the plant touches the 12 leg joints only)")
    with open(os.path.join(out_dir, f"fitted_plant_{args.plant}_{args.stick}.json"), "w") as f:
        json.dump({"plant": args.plant, "stick": args.stick, "draws": n, "rows": res, "fails": FAILS}, f, indent=1)


main()
os.unlink(job)
print("[smoke] " + ("PASS" if not FAILS else f"FAIL ({len(FAILS)}): " + " | ".join(FAILS)), flush=True)
sys.stdout.flush()
os._exit(1 if FAILS else 0)
