"""adr (2026-12-07): automatic domain randomisation of the plant -- the env glue. The state machine: mdp/adr_state.py (AdrState, ONE object
on the env as env.adr); the ranges: robots/h1_2/adr_ranges.py; the gene: robots/h1_2/adr_env_cfg.py (default OFF: nothing calls it unless
a job does).

  adr_reset   reset event (after the trunk's randomize_motor_strength; the gene moves the reset-time mass event add_hand_payload after
              it): for the resetting envs only, tag each env boundary-or-not (AdrState.assign), draw every ADR group (AdrState.draw) and
              write it, ONLY the resetting envs' rows:
                stick  PhysX joint friction (mdp/stick.py's law: static = static_ratio x Fs, dynamic = Fs, Nm), the 13 leg + torso joints
                gain   actuator stiffness AND damping = default x g (s8's dr_gain mechanism) on the actuator groups holding the 12 leg
                       joints; the other groups are left at the default the trunk's randomize_motor_strength (scale 1) wrote
                delay  S8PlantActuator.delay_steps (one d per env, every actuator group)
                com    torso_link CoM = its startup CoM + (x, y, 0) (absolute: no random walk), mass AND inertia = default x m (PhysX)
                misc   leg armature = default x a (PhysX), the IMU mount (roll, pitch) the POLICY's gravity / gyro are read through
                stick + viscous (2026-12-09, only when the table has it): PhysX joint viscous friction (Nm s/rad) of the 12 leg joints, one
                       value per env, in the same friction write (without it: viscous 0, as before)
                enc    (2026-12-09, an extra group) env.encoder_offset of the group's joints (mdp/dr.py: obs + e, target - e)
              Every write is absolute (default x value / startup CoM + value), so a redraw of any env at any time is exact. The PhysX
              properties go through full-size CPU copies read once (_physx): no per-reset full read of every env.
  adr_gate    curriculum term (runs at an episode end BEFORE the event redraws the env): q = the ended episode's mean per-step value of
              the planar velocity-tracking reward kernel, READ from the reward manager's episode sum (no new reward term, no per-step
              cost): q = episode_sum / (weight x step_dt x episode_length). The kernel is the one the policy is paid for
              (track_lin_vel_xy: exp(-|v_cmd,xy - v_xy|^2 / s^2), s the tracking-std ladder's std, command-relative near a small
              command); the gate compares a boundary episode with the NOMINAL envs' running mean of the SAME q, so a ladder step or a
              command-curriculum step moves both sides together. Returns AdrState.log_dict() -> logged as Curriculum/<term>/<key>.
              The QUANTILE rule (adr_rule="quantile", 2026-12-09; mdp/adr_state.py's doc): the same q, scored against a fit
              q ~ a f_s + b (1 - f_s) of the recent nominal episodes; the gate also passes the episode lengths (the step-count check) and
              checks the tracking kernel's parameters (_kernel_key) at every call: a change clears the reference.
  adr_count   (quantile rule only) interval event, every env step, AFTER the command manager and every other interval event (the gene
              appends it last: after lm7h's handover_command_hold, which zeroes held commands): per env, the steps whose command the
              tracking reward scores next at its standing std, |cmd| < the tracking term's own cmd_thr (track_lin_vel_xy_split's gate,
              read from the reward term) -> f_s = standing steps / steps at the episode's end. isaaclab's order: reward(t) reads the
              command computed at the end of step t-1, and the count runs right after it, so the counts of an episode = its length.
  attach_to_runner(env, runner, resume_infos)   train.py: restore the state from a resumed checkpoint's rsl_rl `infos` (None = a
              scratch run or a non-ADR parent -> adr_init), redraw every env at the restored widths, and make runner.save put
              infos["adr"] = the state into every checkpoint. A no-op (returns None) on an env without ADR.

Proof lines: the event prints, at its first call and every PROOF_EVERY calls, the widths and the LIVE values of this call's boundary envs
read back from PhysX / the actuators (the largest distance from the bound they were drawn at); every buffer decision prints one line.
"""
from __future__ import annotations

import torch
from isaaclab.managers import SceneEntityCfg

from . import s8 as S8
from . import stick as ST
from .adr_state import SIDES, AdrState

__all__ = ["adr_reset", "adr_gate", "adr_count", "get_adr", "find_adr", "live_values", "write_group", "restore_from_infos",
           "attach_to_runner"]

PROOF_EVERY = 500
ARM_PREFIX = "armature:"
TORSO = "torso_link"
VISCOUS = "viscous"                     # the stick group's damping parameter (robots/h1_2/adr_ranges.py VISCOUS)


# ── the state object ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
def find_adr(env) -> AdrState | None:
    return getattr(env, "adr", None)


def get_adr(env, event_term_name: str = "adr") -> AdrState:
    """env.adr, created on the first call from the event term's params (the one place the ADR settings live)"""
    a = find_adr(env)
    if a is None:
        p = env.event_manager.get_term_cfg(event_term_name).params
        a = AdrState(p["groups"], p["table"], env.num_envs, env.device, init=p["init"], **p["settings"])
        a.event_term_name = event_term_name
        a.track_term = p["track_term"]
        a.static_ratio = float(p["static_ratio"])
        a.restore = bool(p["restore"])
        a.asset_name = p["asset_cfg"].name
        a.cache = {}
        a.calls = 0
        env.adr = a
        print(f"[adr] state created on the env: groups {a.groups}, widths {a.w}, p_boundary {a.p_boundary}, rho {a.rho}, n_buffer "
              f"{a.n_buffer}, t_hi {a.t_hi} / t_lo {a.t_lo}, delta {a.delta}, w in [{a.w_min}, {a.w_max}], nominal window "
              f"{a.nominal_window} episodes, gate term {a.track_term}"
              + (f"; QUANTILE rule: reference = the last {a.ref_n} timed-out nominal episodes, pass at residual >= their "
                 f"{a.q_pct:g} quantile" if a.rule == "quantile" else ""), flush=True)
    return a


def _ids(env, env_ids) -> torch.Tensor:
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)
    return torch.as_tensor(env_ids, device=env.device, dtype=torch.long)


def _cols(a: AdrState, asset, g: str) -> dict:
    """resolved indices of one group's parameters, cached: joint ids (stick, gain, misc armature), the torso body id (com)"""
    key = ("cols", g)
    if key not in a.cache:
        names = a.params[g]
        jid = lambda n: asset.find_joints(f"^{n}$")[0][0]
        if g == "stick":
            assert ST._isaac_sim_major() >= 5, "[adr stick] Isaac Sim >= 5 needed: below 5 PhysX reads joint friction as a unitless coefficient"
            fs = [i for i, n in enumerate(names) if n != VISCOUS]          # the Fs columns (all of them without a viscous parameter)
            j = [jid(names[i]) for i in fs]
            legs = [ji for i, ji in zip(fs, j) if names[i] != "torso_joint"]
            assert VISCOUS not in names or len(legs) == 12, f"[adr stick] viscous damping on the 12 leg joints, found {len(legs)}"
            a.cache[key] = {"joints": j, "fs": fs, "visc": names.index(VISCOUS) if VISCOUS in names else None, "legs": legs}
        elif g == "enc":
            a.cache[key] = {"joints": [jid(n) for n in names]}
        elif g == "gain":
            j = [jid(n) for n in names]
            acts = [act for act in asset.actuators.values() if set(S8._act_cols(act, "cpu").tolist()) & set(j)]
            assert all(not act.is_implicit_model for act in acts), "[adr gain] explicit actuators only (an implicit one needs a sim write)"
            a.cache[key] = {"joints": j, "acts": acts}
        elif g == "misc":
            arm = [i for i, n in enumerate(names) if n.startswith(ARM_PREFIX)]
            a.cache[key] = {"arm_pos": arm, "joints": [jid(names[i][len(ARM_PREFIX):]) for i in arm],
                            "roll": names.index("imu_roll"), "pitch": names.index("imu_pitch")}
        elif g == "com":
            b = asset.find_bodies(f"^{TORSO}$")[0]
            assert len(b) == 1, f"[adr com] one {TORSO} body, got {b}"
            a.cache[key] = {"body": int(b[0]), "x": names.index("com_x"), "y": names.index("com_y"), "m": names.index("mass")}
        else:
            a.cache[key] = {}
    return a.cache[key]


# ── the writes (absolute values, only the given envs) ──────────────────────────────────────────────────────────────────────────────
def _physx(a: AdrState, key: str, getter) -> torch.Tensor:
    """the FULL (num_envs, ...) CPU tensor of one PhysX property, read ONCE (at the first ADR write, after the startup events) and kept up
    to date by the ADR's own writes. PhysX's setters take the full tensor plus the env indices and apply only those rows; its getters read
    every env (measured 2026-12-07: ~1-3 us per env per call, i.e. ~10-25 ms per call at 8192 envs), so a fresh read at every reset step
    would cost more than the rest of the event. Valid because nothing else writes these rows at reset: joint friction and armature are
    the ADR's alone (the stick gene and s8's armature / CoM events are refused next to ADR), and the only other reset-time mass writer,
    add_hand_payload, runs AFTER events.adr (the gene moves it there) and reads PhysX fresh, so the wrist rows this cache leaves stale
    are overwritten in the same reset."""
    if key not in a.cache:
        a.cache[key] = getter().clone()
    return a.cache[key]


def write_group(env, a: AdrState, g: str, ids: torch.Tensor, vals: torch.Tensor):
    """write one group's drawn values (len(ids), num params of g) into the simulator / the actuators for the envs `ids` only"""
    asset = env.scene[a.asset_name]
    view = asset.root_physx_view
    c = _cols(a, asset, g)
    if g == "stick":                    # = mdp.stick.write_stick_friction (Isaac Lab's write_joint_friction_coefficient_to_sim) without its full read
        j, ic, v = c["joints"], ids.cpu(), vals.cpu().float()
        fs, fs_dev = v[:, c["fs"]], vals[:, c["fs"]]                               # = v, vals without a viscous parameter
        fp = _physx(a, "friction", view.get_dof_friction_properties)               # (N, J, 3): static, dynamic, viscous
        fp[ic[:, None], j, 0] = a.static_ratio * fs
        fp[ic[:, None], j, 1] = fs
        fp[ic[:, None], j, 2] = 0.0
        if c["visc"] is not None:                                                  # the 12 leg joints' passive damping, Nm s/rad
            fp[ic[:, None], c["legs"], 2] = v[:, c["visc"]].unsqueeze(1)
        view.set_dof_friction_properties(fp, indices=ic)
        d = asset.data
        d.joint_friction_coeff[ids[:, None], j] = a.static_ratio * fs_dev
        d.joint_dynamic_friction_coeff[ids[:, None], j] = fs_dev
        d.joint_viscous_friction_coeff[ids[:, None], j] = 0.0
        if c["visc"] is not None:
            d.joint_viscous_friction_coeff[ids[:, None], c["legs"]] = vals[:, c["visc"]].unsqueeze(1)
    elif g == "enc":                    # the encoder offsets the policy's observation and target carry (mdp/dr.py), absolute
        from .dr import encoder_offset_buffer
        encoder_offset_buffer(env, a.asset_name)[ids[:, None], c["joints"]] = vals
    elif g == "gain":                   # s8's dr_gain: kp AND kd = default x g; only the actuator groups holding table joints
        gain = torch.ones(len(ids), asset.num_joints, device=env.device)
        gain[:, c["joints"]] = vals
        for act in c["acts"]:
            cc = S8._act_cols(act, env.device)
            act.stiffness[ids] = asset.data.default_joint_stiffness[ids][:, cc] * gain[:, cc]
            act.damping[ids] = asset.data.default_joint_damping[ids][:, cc] * gain[:, cc]
    elif g == "delay":
        for act in S8._plant_actuators(asset):
            act.delay_steps[ids] = vals[:, 0]
    elif g == "com":                    # absolute: the startup CoM + (x, y, 0); mass and inertia = default x m (uniform density)
        b, ic, v = c["body"], ids.cpu(), vals.cpu()
        coms = _physx(a, "coms", view.get_coms)
        com0 = _physx(a, "com0", lambda: coms[:, b, :3])                              # the startup CoM, before any ADR write
        coms[ic, b, 0] = com0[ic, 0] + v[:, c["x"]]
        coms[ic, b, 1] = com0[ic, 1] + v[:, c["y"]]
        coms[ic, b, 2] = com0[ic, 2]
        view.set_coms(coms, ic)
        m = v[:, c["m"]]
        masses = _physx(a, "masses", view.get_masses)
        masses[ic, b] = asset.data.default_mass[ic, b].cpu() * m
        view.set_masses(masses, ic)
        inert = _physx(a, "inertias", view.get_inertias)
        inert[ic, b] = asset.data.default_inertia[ic, b].cpu() * m.unsqueeze(1)
        view.set_inertias(inert, ic)
    elif g == "misc":                   # leg armature = default x a (= Isaac Lab's write_joint_armature_to_sim without its full copy); IMU mount
        j, ic = c["joints"], ids.cpu()
        arm = asset.data.default_joint_armature[ids][:, j] * vals[:, c["arm_pos"]]
        cache = _physx(a, "armature", view.get_dof_armatures)
        cache[ic[:, None], j] = arm.cpu()
        view.set_dof_armatures(cache, indices=ic)
        asset.data.joint_armature[ids[:, None], j] = arm
        S8.imu_mount_buffer(env)[ids] = torch.stack([vals[:, c["roll"]], vals[:, c["pitch"]]], dim=1)
    else:
        raise AssertionError(f"[adr] unknown group {g!r}")


def live_values(env, a: AdrState, g: str, ids: torch.Tensor) -> torch.Tensor:
    """(len(ids), num params of g): what the simulator / the actuators hold NOW for the envs `ids`, in the table's units (read back:
    PhysX friction / CoM / mass / armature, the actuators' stiffness and delay, the IMU mount buffer)"""
    asset = env.scene[a.asset_name]
    c = _cols(a, asset, g)
    ic = ids.cpu()
    if g == "stick":
        fp = ST.stick_live_fs(asset)[ic]
        out = torch.zeros(len(ids), len(a.params[g]))
        out[:, c["fs"]] = fp[:, c["joints"], 1]
        if c["visc"] is not None:                       # the 12 legs carry one value: the one farthest from their mean shows a split
            vl = fp[:, c["legs"], 2]
            out[:, c["visc"]] = torch.gather(vl, 1, (vl - vl.mean(dim=1, keepdim=True)).abs().argmax(dim=1, keepdim=True)).squeeze(1)
        return out.to(env.device)
    if g == "enc":
        from .dr import encoder_offset_buffer
        return encoder_offset_buffer(env, a.asset_name)[ids][:, c["joints"]].clone()
    if g == "gain":
        kp = torch.zeros(len(ids), asset.num_joints, device=env.device)
        for act in asset.actuators.values():
            cc = S8._act_cols(act, env.device)
            kp[:, cc] = act.stiffness[ids] / asset.data.default_joint_stiffness[ids][:, cc].clamp(min=1e-9)
        return kp[:, c["joints"]]
    if g == "delay":
        return S8._plant_actuators(asset)[0].delay_steps[ids].unsqueeze(1).clone()
    if g == "com":
        b = c["body"]
        out = torch.zeros(len(ids), 3)
        d = asset.root_physx_view.get_coms()[ic, b, :3] - a.cache["com0"][ic]
        out[:, c["x"]], out[:, c["y"]] = d[:, 0], d[:, 1]
        out[:, c["m"]] = asset.root_physx_view.get_masses()[ic, b] / asset.data.default_mass[ic, b].cpu()
        return out.to(env.device)
    if g == "misc":
        out = torch.zeros(len(ids), len(a.params[g]), device=env.device)
        arm = asset.root_physx_view.get_dof_armatures()[ic][:, c["joints"]].to(env.device)
        out[:, c["arm_pos"]] = arm / asset.data.default_joint_armature[ids][:, c["joints"]].clamp(min=1e-12)
        rp = S8.imu_mount_buffer(env)[ids]
        out[:, c["roll"]], out[:, c["pitch"]] = rp[:, 0], rp[:, 1]
        return out
    raise AssertionError(f"[adr] unknown group {g!r}")


# ── the event and the curriculum term ──────────────────────────────────────────────────────────────────────────────────────────────
def adr_reset(env, env_ids, groups: list, table: dict, init: dict, settings: dict, track_term: str = "track_lin_vel_xy",
              static_ratio: float = 1.0, restore: bool = True, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), plant: dict | None = None):
    """reset event: tag + draw + write every ADR group for the resetting envs (module doc). The parameters are read by get_adr once.
    plant = provenance only (the fitted plant the table was centred on, robots/h1_2/fitted_plants.py; nothing reads it)."""
    a = get_adr(env)
    ids = _ids(env, env_ids)
    valid = env.episode_length_buf[ids] > 0                    # 0 = the initial env.reset() (or a redraw before the first step)
    k, side = a.assign(len(ids))
    a.begin_episodes(ids, k, side, valid)
    vals = {g: a.draw(g, k, side) for g in a.groups}
    for g in a.groups:
        write_group(env, a, g, ids, vals[g])
    a.calls += 1
    if a.calls == 1 or a.calls % PROOF_EVERY == 0:
        _proof(env, a, ids, k, side)


def _proof(env, a: AdrState, ids, k, side):
    parts = []
    for gi, g in enumerate(a.groups):
        lo, hi = a.bounds(g)
        live = live_values(env, a, g, ids)
        txt = f"{g} w {a.w[g]:g}"
        for si, sd in enumerate(SIDES):
            m = (k == gi) & (side == si)
            if bool(m.any()):
                ref = lo if si == 0 else hi
                txt += f", {sd} x{int(m.sum())} max |live - bound| {float((live[m] - ref).abs().max()):.1e}"
        inside = ((live >= lo - 1e-5 * (1 + lo.abs())) & (live <= hi + 1e-5 * (1 + hi.abs()))).all(dim=1)
        txt += f", inside [lo, hi] {int(inside.sum())}/{len(ids)}"
        parts.append(txt)
    print(f"[adr] reset call {a.calls}, {len(ids)} envs drawn, {int((k >= 0).sum())} boundary; LIVE read-back: " + "; ".join(parts), flush=True)


def _kernel_key(env, a: AdrState) -> list:
    """the tracking term's numeric parameters (std = the ladder's rung, std_stand, cref, fmin, cmd_thr), [[name, value], ...] sorted: the
    kernel q is averaged over (its weight is divided out of q, so it is not part of the key)"""
    p = env.reward_manager.get_term_cfg(a.track_term).params
    return [[k, float(v)] for k, v in sorted(p.items()) if isinstance(v, (int, float)) and not isinstance(v, bool)]


def adr_count(env, env_ids, event_term_name: str = "adr"):
    """interval event of the quantile rule (module doc): + 1 step and + 1[|cmd| < cmd_thr] per env"""
    a = get_adr(env, event_term_name)
    p = env.reward_manager.get_term_cfg(a.track_term).params
    cmd = env.command_manager.get_command(p.get("command_name", "base_velocity"))
    a.count_steps(torch.linalg.norm(cmd, dim=1) < float(p["cmd_thr"]))


def adr_gate(env, env_ids, event_term_name: str = "adr") -> dict:
    """curriculum term: score the ended episodes (module doc); returns the log dict (Curriculum/<term>/<key>)"""
    a = get_adr(env, event_term_name)
    if a.rule == "quantile" and a.check_kernel(_kernel_key(env, a)):
        print(f"[adr] step {env.common_step_counter}: tracking kernel now {dict(map(tuple, a.kernel))} (change {a.kernel_changes}): the "
              f"reference ring cleared, every running episode unscored (it straddles two kernels)", flush=True)
    if env_ids is None or isinstance(env_ids, slice) or len(env_ids) == 0:      # compute(None) on a resume: nothing ended
        return a.log_dict()
    ids = _ids(env, env_ids)
    rm = env.reward_manager
    w = float(rm.get_term_cfg(a.track_term).weight)
    L = env.episode_length_buf[ids].clamp(min=1).float()
    q = rm._episode_sums[a.track_term][ids] / (w * env.step_dt * L)
    if a.rule == "quantile":
        for g, sd, m, w0, w1 in a.end_episodes(ids, env.termination_manager.time_outs[ids], q, L):
            verdict = "WIDEN" if w1 > w0 else ("SHRINK" if w1 < w0 else ("hold (at a limit)" if m >= a.t_hi or m <= a.t_lo else "hold"))
            r = a.ref
            print(f"[adr] step {env.common_step_counter}: {g} {sd} buffer full ({a.n_buffer} episodes), pass mean {m:.3f} (widen >= "
                  f"{a.t_hi}, shrink <= {a.t_lo}; QUANTILE reference a {r.a:.4f} b {r.b:.4f} r05 {r.r05:+.4f}{'' if r.line else ' (mean)'} "
                  f"over {r.count} nominal episodes, nominal pass {round(a.nominal_pass, 3) if a.nominal_pass is not None else None}, "
                  f"{g} {sd} pass {a.edge_pass[2 * a.groups.index(g) + SIDES.index(sd)]:.3f}; step-count mismatches {a.count_mismatch}) "
                  f"-> {verdict}: w {w0:g} -> {w1:g}", flush=True)
        return a.log_dict()
    for g, sd, m, w0, w1 in a.end_episodes(ids, env.termination_manager.time_outs[ids], q):
        verdict = "WIDEN" if w1 > w0 else ("SHRINK" if w1 < w0 else ("hold (at a limit)" if m >= a.t_hi or m <= a.t_lo else "hold"))
        print(f"[adr] step {env.common_step_counter}: {g} {sd} buffer full ({a.n_buffer} episodes), pass mean {m:.3f} (widen >= {a.t_hi}, "
              f"shrink <= {a.t_lo}; q_nom {a.nominal_q:.4f}, nominal pass {a.nominal_pass if a.nominal_pass is None else round(a.nominal_pass, 3)}) "
              f"-> {verdict}: w {w0:g} -> {w1:g}", flush=True)
    return a.log_dict()


# ── checkpoint (train.py) ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def restore_from_infos(env, infos) -> str:
    """load the state from a checkpoint's rsl_rl `infos` (or start at adr_init: no state / adr_restore False), then redraw EVERY env at
    the restored widths (the initial reset drew them at adr_init; the redrawn episodes are not scored, like every first episode)"""
    a = find_adr(env)
    sd = infos.get("adr") if isinstance(infos, dict) else None
    msg = a.load_state_dict(sd if a.restore else None) + ("" if a.restore else " (adr_restore False: the checkpoint's state ignored)")
    p = env.event_manager.get_term_cfg(a.event_term_name).params
    adr_reset(env, None, **p)
    cm = getattr(env, "curriculum_manager", None)          # the log shows the restored state from the first iteration on (extras["log"]
    if cm is not None:                                     # is otherwise rewritten only at the next reset step)
        for name, tc in zip(cm._term_names, cm._term_cfgs):
            if tc.func is adr_gate:
                cm._curriculum_state[name] = a.log_dict()
                env.extras.setdefault("log", {}).update({f"Curriculum/{name}/{k}": v for k, v in a.log_dict().items()})
    return msg


def attach_to_runner(env, runner, resume_infos=None, resumed: bool = False):
    """train.py hook (module doc). -> None without ADR, else the restore message ('' for a scratch run)"""
    a = find_adr(env)
    if a is None:
        return None
    msg = restore_from_infos(env, resume_infos) if resumed else ""
    if msg:
        print(f"[adr] {msg}", flush=True)
    save = runner.save

    def save_with_adr(path, infos=None):
        infos = dict(infos) if infos else {}
        infos["adr"] = a.state_dict()
        return save(path, infos)

    runner.save = save_with_adr
    print(f"[adr] every checkpoint carries the ADR state in its infos['adr'] (widths now {a.w})", flush=True)
    return msg
