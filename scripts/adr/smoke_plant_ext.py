"""smoke of the EXTENDED fitted plant (2026-12-09, tier A: + passive damping + encoder centres) in the REAL task: Unitree-H1_2-LM7U built by
the row's own edit line (study_s8_sr with s8_t41's levers, dr_gain / dr_delay / dr_com / dr_misc / dr_enc_ankle 0, stick friction centred
per side, history 5, ADR over the five groups + enc with adr_plant="<plant>_x"), <= 64 envs, zero actions, short episodes. No runner, no
training, no logger, no wandb. Read back FROM PHYSX AND THE ENV BUFFERS (not from the ADR state), every reset:
  damping   PhysX joint viscous friction (column 2 of get_dof_friction_properties) of the 12 leg joints: one value per env on all 12,
            inside fitted_plants.ext_bands(<plant>_x)["damp_scale"], the band ends reached by the stick group's boundary envs; the torso
            and every arm / hand joint 0. Before that, WHAT PASSIVE DAMPING THE ISAAC LEGS CARRY WITHOUT IT: the PhysX drive damping
            (get_dof_dampings: the explicit actuators leave it 0), the default viscous coefficient the asset came with, the links'
            PhysX linear / angular damping (USD), the URDF's <dynamics> tags
  encoder   env.encoder_offset of the 13 leg + torso joints inside their enc band (ends reached), 0 on every other joint; the trunk's
            encoder event and ladder gone from the managers
  the path  (a) the action term: with zero actions its leg targets = default - e of the offsets the step was processed with; (b) the
            policy's joint_pos_rel term (its own func and params) = q - default + e after the step
  the rest  every ADR group's live values (mdp/adr.py live_values: PhysX / actuators / buffers) inside the group's bounds at its width

    ROBOT_ASSETS_DIR=<aspired-isaac-lab>/assets PYTHONPATH=<checkout>/source/unitree_rl_lab \\
        python scripts/adr/smoke_plant_ext.py --plant n3best [--num_envs 64 --steps 300 --episode_s 1.0]
"""
import argparse
import json
import os
import sys
import tempfile

from isaaclab.app import AppLauncher

S8_T41 = ('walk_nominal_y=0.1107, width_target=0.317, width_std=0.0505, near_walk=0.24, lin_cref=0.1099, ang_cref=0.0878, lin_l1_w=-1.1708, '
          'pose_legs_w=2.5747, torso_dev_w=-1.8805, stance_anchor="hold", dr_gain=0, dr_fric=0.07, dr_delay=0, dr_com=0, dr_enc_ankle=0, '
          'dr_misc=0, stop_place_w=46.0521, feet_step_price_w=-3.4692, vy_roll_w=-0.9802, yaw_l1_w=-35.0771, stand_roll_w=-0.5, '
          'enc_ap_top=0.0323, enc_floor=0.0232')          # s8_t41's overrides.json, the five ADR-driven groups' s8 scales 0 (enc too)
GENE = '__import__("unitree_rl_lab.tasks.locomotion.robots.h1_2.sr_env_cfg", fromlist=["x"]).study_s8_sr'
BANK = 'self.events.reset_pose_bank.params.__setitem__("bank", "balance_p16c_sw_enc01_2026-10-22_ff_2026-12-08.pt")'
GROUPS_X = '("stick", "gain", "delay", "com", "misc", "enc")'
ap = argparse.ArgumentParser()
ap.add_argument("--plant", required=True, choices=("n3best", "g3", "span"))
ap.add_argument("--num_envs", type=int, default=64)
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--episode_s", type=float, default=1.0)
ap.add_argument("--out", default=None, help="a scratch directory for the job json and the result json (default: a temp dir)")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
assert args.num_envs <= 64, "the smoke runs <= 64 envs"
app = AppLauncher(args).app

PLANT = args.plant + "_x"
EDIT = f'{GENE}(self, {S8_T41}, stick=True, stick_centre="side", history_length=5, adr=True, adr_groups={GROUPS_X}, adr_plant="{PLANT}")'
out_dir = args.out or tempfile.mkdtemp(prefix="plant_ext_smoke_")
os.makedirs(out_dir, exist_ok=True)
fd, job = tempfile.mkstemp(suffix=".json", prefix="plant_ext_smoke_", dir=out_dir)
with os.fdopen(fd, "w") as f:
    json.dump({"job": "plant_ext_smoke", "edit_raw": [EDIT, BANK]}, f)
os.environ["QUEUE_JOB_JSON"] = job

import gymnasium as gym  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401
import torch  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import unitree_rl_lab  # noqa: E402
import unitree_rl_lab.tasks  # noqa: E402,F401
from unitree_rl_lab.tasks.locomotion.mdp import adr as ADR  # noqa: E402
from unitree_rl_lab.tasks.locomotion.robots.h1_2 import adr_ranges as RA  # noqa: E402
from unitree_rl_lab.tasks.locomotion.robots.h1_2 import fitted_plants as FP  # noqa: E402

TASK = "Unitree-H1_2-LM7U"
FAILS = []


def check(c, msg):
    print(("[smoke]  ok  " if c else "[smoke]  FAIL ") + msg, flush=True)
    if not c:
        FAILS.append(msg)


def passive_today(base, r):
    """what passive joint damping the Isaac model carries apart from the ADR's viscous column (module doc)"""
    from pxr import PhysxSchema
    import omni.usd
    drive = r.root_physx_view.get_dof_dampings()
    visc0 = r.data.default_joint_viscous_friction_coeff
    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath(r.cfg.prim_path.replace(".*", "0").replace("env_.*", "env_0"))
    lin, ang, n = [], [], 0
    for prim in stage.Traverse():
        if not str(prim.GetPath()).startswith(str(root.GetPath()) + "/"):
            continue
        if prim.HasAPI(PhysxSchema.PhysxRigidBodyAPI):
            api = PhysxSchema.PhysxRigidBodyAPI(prim)
            lin.append(float(api.GetLinearDampingAttr().Get() or 0.0))
            ang.append(float(api.GetAngularDampingAttr().Get() or 0.0))
            n += 1
    urdf = getattr(base.cfg.scene.robot.spawn, "asset_path", "")
    dyn = open(urdf).read().count("<dynamics") if urdf and os.path.isfile(urdf) else None
    return {"drive_damping_max": float(drive.abs().max()), "default_viscous_max": float(visc0.abs().max()), "links": n,
            "link_linear_damping_max": max(lin) if lin else None, "link_angular_damping_max": max(ang) if ang else None,
            "urdf": urdf, "urdf_dynamics_tags": dyn}


def main():
    print(f"[smoke] unitree_rl_lab from {list(unitree_rl_lab.__path__)}; plant {PLANT}", flush=True)
    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    cfg.scene.num_envs = args.num_envs
    cfg.seed = 1
    cfg.episode_length_s = float(args.episode_s)
    env = gym.make(TASK, cfg=cfg)
    base = env.unwrapped
    r = base.scene["robot"]
    env.reset()
    a = base.adr
    ev_terms = [n for terms in base.event_manager.active_terms.values() for n in terms]
    cur_terms = list(base.curriculum_manager.active_terms)
    check(set(a.groups) == set(RA.GROUPS) | {"enc"} and base.event_manager.get_term_cfg("adr").params["plant"] == FP.provenance(PLANT)
          and RA.VISCOUS in a.params["stick"] and len(a.params["enc"]) == 13,
          f"env.adr over {a.groups} at widths {a.w}; stick parameters {len(a.params['stick'])} (13 Fs + {RA.VISCOUS}), enc {len(a.params['enc'])} "
          f"joints; events.adr.params.plant = {FP.provenance(PLANT)}")
    check("encoder_offset" not in ev_terms and not any("enc" in n and "ladder" in n for n in cur_terms) and "adr" in ev_terms,
          f"the trunk's encoder event and ladder are gone: events {sorted(n for n in ev_terms if 'enc' in n) or 'none with enc'}, curriculum "
          f"{sorted(n for n in cur_terms if 'enc' in n) or 'none with enc'}; env.encoder_offset has one writer (events.adr)")
    today = passive_today(base, r)
    check(today["drive_damping_max"] == 0.0 and today["default_viscous_max"] == 0.0 and (today["link_angular_damping_max"] or 0.0) == 0.0
          and (today["link_linear_damping_max"] or 0.0) == 0.0 and today["urdf_dynamics_tags"] == 0,
          f"passive damping the Isaac model carries WITHOUT the viscous column: PhysX drive damping max {today['drive_damping_max']:g} (explicit "
          f"actuators), the asset's default viscous coefficient max {today['default_viscous_max']:g}, {today['links']} links' PhysX damping "
          f"linear max {today['link_linear_damping_max']} / angular max {today['link_angular_damping_max']}, URDF {os.path.basename(today['urdf'])} "
          f"<dynamics> tags {today['urdf_dynamics_tags']} -> the viscous value IS the total passive joint damping (MuJoCo: damping replaced)")

    legs = [r.find_joints(f"^{j}$")[0][0] for j in RA.LEG_JOINTS]
    torso = r.find_joints("^torso_joint$")[0][0]
    enc_j = [r.find_joints(f"^{j}$")[0][0] for j in a.params["enc"]]
    rest = [j for j in range(r.num_joints) if j not in legs]
    not_enc = [j for j in range(r.num_joints) if j not in enc_j]
    term = base.action_manager.get_term("JointPositionAction")
    t_ids = term._joint_ids if not isinstance(term._joint_ids, slice) else list(range(r.num_joints))
    t_ids = [int(x) for x in t_ids]
    col = {j: t_ids.index(j) for j in legs}
    pcfg = dict(zip(base.observation_manager._group_obs_term_names["policy"], base.observation_manager._group_obs_term_cfgs["policy"]))["joint_pos_rel"]
    p_ids = pcfg.params["asset_cfg"].joint_ids
    p_ids = list(range(r.num_joints)) if isinstance(p_ids, slice) else [int(x) for x in p_ids]

    V, E, spread, visc_rest, enc_rest, act_err, obs_err, live_out = [], [], [], [], [], [], [], []

    def read(ids):
        ic = ids.cpu()
        fp = r.root_physx_view.get_dof_friction_properties()[ic]
        vl = fp[:, legs, 2]
        V.append(vl[:, 0].double())
        spread.append(float((vl.max(dim=1).values - vl.min(dim=1).values).max()))
        visc_rest.append(float(fp[:, rest, 2].abs().max()))
        e = base.encoder_offset[ids]
        E.append(e[:, enc_j].double().cpu())
        enc_rest.append(float(e[:, not_enc].abs().max()) if not_enc else 0.0)
        for g in a.groups:
            lo, hi = a.bounds(g)
            live = ADR.live_values(base, a, g, ids)
            tol = 1e-5 * (1 + torch.maximum(lo.abs(), hi.abs()))
            live_out.append(int(((live < lo - tol) | (live > hi + tol)).any(dim=1).sum()))

    every = torch.arange(base.num_envs, device=base.device)
    read(every)
    act0 = torch.zeros(base.num_envs, base.action_manager.total_action_dim, device=base.device)
    bad, resets = 0, 0
    for _ in range(args.steps):
        e_before = base.encoder_offset.clone()
        obs, rew, terminated, truncated, extras = env.step(act0)
        bad += int(not torch.isfinite(r.data.joint_pos).all()) + int(not torch.isfinite(obs["policy"]).all())
        want = r.data.default_joint_pos[:, legs] - e_before[:, legs]                       # zero actions: target = default - e
        got = term._processed_actions[:, [col[j] for j in legs]]
        act_err.append(float((got - want).abs().max()))
        o = pcfg.func(base, **pcfg.params)                                                  # the policy's own term, after the resets
        o_want = (r.data.joint_pos - r.data.default_joint_pos + base.encoder_offset)[:, p_ids]
        obs_err.append(float((o - o_want).abs().max()))
        just = (base.episode_length_buf == 0).nonzero().flatten()
        if len(just):
            resets += len(just)
            read(just)
    n = base.num_envs + resets
    print(f"[smoke] {args.steps} steps, {resets} env resets: {n} draws read back", flush=True)
    check(bad == 0, f"no non-finite joint state / policy observation in {args.steps} steps")

    res = {"plant": PLANT, "draws": n, "passive_today": today, "widths": dict(a.w)}
    xb = FP.ext_bands(PLANT)
    v = torch.cat(V)
    lo, hi = a.bounds("stick")
    i = a.params["stick"].index(RA.VISCOUS)
    vlo, vhi = float(lo[i]), float(hi[i])
    tol = 1e-6
    ends = abs(float(v.min()) - vlo) < tol and abs(float(v.max()) - vhi) < tol
    res["viscous"] = dict(band=xb["damp_scale"], at_w=(vlo, vhi), min=float(v.min()), mean=float(v.mean()), max=float(v.max()))
    check(abs(vlo - xb["damp_scale"][0]) < tol and abs(vhi - xb["damp_scale"][1]) < tol and float(v.min()) >= vlo - tol and float(v.max()) <= vhi + tol
          and ends and max(spread) < 1e-7 and max(visc_rest) == 0.0,
          f"damping: PhysX viscous of the 12 leg joints {float(v.min()):.5f} / {float(v.mean()):.5f} / {float(v.max()):.5f} Nm s/rad (min / mean / "
          f"max over {n} draws) inside the w {a.w['stick']:g} band {vlo:.5f} .. {vhi:.5f} = ext_bands {xb['damp_scale'][0]:.5f} .. "
          f"{xb['damp_scale'][1]:.5f}, both ends reached; one value per env on all 12 (max spread {max(spread):.1e}); torso / arms / hands 0 "
          f"(max {max(visc_rest):g})")
    Ex = torch.cat(E)
    lo, hi = a.bounds("enc")
    rows, ok = {}, True
    for k, jn in enumerate(a.params["enc"]):
        x = Ex[:, k]
        el, eh = float(lo[k]), float(hi[k])
        key = [kk for kk, j in FP.ENC_JOINT.items() if j == jn]
        want = xb[key[0]] if key else (-0.02, 0.02)
        rows[jn] = dict(band=want, min=float(x.min()), mean=float(x.mean()), max=float(x.max()))
        ok &= abs(el - want[0]) < tol and abs(eh - want[1]) < tol and float(x.min()) >= el - tol and float(x.max()) <= eh + tol
        ok &= abs(float(x.min()) - el) < tol and abs(float(x.max()) - eh) < tol
        print(f"  enc {jn:<24} band {want[0]:+.5f} .. {want[1]:+.5f}   read back {float(x.min()):+.5f} / {float(x.mean()):+.5f} / {float(x.max()):+.5f}",
              flush=True)
    res["enc"] = rows
    check(ok and max(enc_rest) == 0.0, f"encoder: env.encoder_offset of the 13 enc joints inside their band, both ends reached; every other "
          f"joint 0 (max {max(enc_rest):g})")
    check(max(act_err) < 1e-6, f"the action term: leg targets with zero actions = default - e (the offsets the step ran with), max |diff| "
          f"{max(act_err):.1e} over {args.steps} steps")
    check(max(obs_err) < 1e-6, f"the policy's joint_pos_rel term ({pcfg.func.__name__}) = q - default + e after every step, max |diff| "
          f"{max(obs_err):.1e}")
    check(sum(live_out) == 0, f"every ADR group's live values (PhysX / actuators / buffers) inside its bounds: {sum(live_out)} env-groups out")
    res["action_err"], res["obs_err"], res["fails"] = max(act_err), max(obs_err), FAILS
    with open(os.path.join(out_dir, f"plant_ext_{PLANT}.json"), "w") as f:
        json.dump(res, f, indent=1)


main()
os.unlink(job)
print("[smoke] " + ("PASS" if not FAILS else f"FAIL ({len(FAILS)}): " + " | ".join(FAILS)), flush=True)
sys.stdout.flush()
os._exit(1 if FAILS else 0)
