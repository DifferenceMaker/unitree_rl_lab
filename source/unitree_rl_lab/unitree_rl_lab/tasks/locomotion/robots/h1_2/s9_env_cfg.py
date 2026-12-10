"""study s9 (2026-12-10): LIVE LOW RUNGS (slow commands from standstill: forward / backward, sideways, turning) at the quality of
sr1_stick_hist_adr, the better of the two best robot walks of 2026-12-10. Design: aspired-isaac-lab scripts/study/S9_DESIGN.md, space
space_s9.yaml. J = the Exam #6 score of ONE run per setting; the top settings are confirmed at two more seeds.

PARENT = sr1_stick_hist_adr_2026-12-08 @196946 = sr_env_cfg.study_s8_sr(s8_t41's levers, stick friction about the L/R mean under ADR over
the stick group, 5 frames of history) + the handover bank of 2026-12-08. study_s9 FIRST re-applies that recipe (Rule 36: terms do not
travel with a checkpoint), so study_s9 with every keyword at its default builds the parent's job exactly. ONE difference to the
parent's params/env.yaml, and it is not a lever: stick_ranges' ankle-roll friction was re-measured on 2026-12-10 (0.83 / 0.74 ->
1.11 / 0.99 Nm), so the ankle-roll band is drawn about the L/R mean 1.05 Nm instead of 0.785 (the only two rows that differ).

LEVERS (default = the parent's value, the term untouched; mechanisms and worked numbers: mdp/s9.py):
  lin_win_s     track_lin_vel_xy graded on the MEAN planar velocity error of the last lin_win_s seconds     parent 0 (every 20 ms)
  yaw_win_s     track_ang_vel_z, track_yaw (L2), track_yaw_l1 graded on the MEAN yaw-rate error            parent 0
                a window below two env steps (< 0.03 s) = off; 0.375 s = one step of the 0.75 s gait, 0.75 s = one stride
  rate_slow     action_rate x rate_slow inside the slow command band                                       parent 1
  energy_slow   energy x energy_slow inside the slow band (on top of its moving_scale 0.5)                 parent 1
  caps_slow     feet_force_cap AND knee_torque_cap x caps_slow inside the slow band                        parent 1
  width_slow    feet_width_walking x width_slow inside the slow band where a sideways speed is commanded   parent 1
  adr_wmax      the ADR's widest stick-friction band, w_max in [0, 1]: half-width 0.10 + 0.40 w of each joint's centre. 0 = the
                parent's world (its ADR never widened: the old pass rule; band x0.90 .. x1.10); > 0 = the quantile pass rule of
                2026-12-09, which does widen, stopped at w_max (1 = x0.50 .. x1.50 = sr2_adr's band)
The slow band (mdp/s9.py slow_band): the observed command norm in [0.03, 0.25] in full, fading to nothing at 0.40; a stand and a normal
walk keep every parent price.
"""
from unitree_rl_lab.tasks.locomotion import mdp
from unitree_rl_lab.tasks.locomotion.mdp import s9 as S9

from .sr_env_cfg import study_s8_sr

S9_PARENT = dict(milestone="sr1_stick_hist_adr_2026-12-08", it=196946, task="Unitree-H1_2-LM7U")
# = milestone_checkpoints/sr1_stick_hist_adr_2026-12-08/overrides.json (the sr1 job's S8_LEVERS = s8_t41's + SR1_OPTIONS + SR1_BANK)
T41 = dict(walk_nominal_y=0.1107, width_target=0.317, width_std=0.0505, near_walk=0.24, lin_cref=0.1099, ang_cref=0.0878, lin_l1_w=-1.1708,
           pose_legs_w=2.5747, torso_dev_w=-1.8805, stance_anchor="hold", dr_gain=0.8636, dr_fric=0.07, dr_delay=0.3521, dr_com=0.5693,
           dr_enc_ankle=0.55, dr_misc=0.7825, stop_place_w=46.0521, feet_step_price_w=-3.4692, vy_roll_w=-0.9802, yaw_l1_w=-35.0771,
           stand_roll_w=-0.5, enc_ap_top=0.0323, enc_floor=0.0232)
SR1 = dict(stick=True, stick_centre="pair_mean", history_length=5, adr=True, adr_groups=("stick",))
BANK = "balance_p16c_sw_enc01_2026-10-22_ff_2026-12-08.pt"
P0 = dict(lin_win_s=0.0, yaw_win_s=0.0, rate_slow=1.0, energy_slow=1.0, caps_slow=1.0, width_slow=1.0, adr_wmax=0.0)
RANGE = dict(lin_win_s=(0.0, 0.8), yaw_win_s=(0.0, 0.8), rate_slow=(0.3, 1.0), energy_slow=(0.0, 1.0), caps_slow=(0.25, 1.0),
             width_slow=(0.0, 1.0), adr_wmax=(0.0, 1.0))
WIN_OFF_S = 0.03           # a window below two env steps (2 x 0.02 s) is the parent's per-step grading: the term stays untouched
ADR_OFF = 0.005            # adr_wmax below this = the parent's ADR (rho rule, never widened)
W_ACTION_RATE, W_ENERGY, W_FORCE_CAP, W_KNEE_CAP, W_WIDTH = -0.647, -0.01, -0.0162, -0.2, 1.5     # the parent's weights (asserted)


def _same(a, b) -> bool:
    return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b)))


def _check(name: str, v) -> float:
    lo, hi = RANGE[name]
    assert lo <= float(v) <= hi, f"[s9] {name} {v} outside [{lo}, {hi}]"
    return float(v)


def _term(cfg, name: str, func, weight: float):
    t = getattr(cfg.rewards, name, None)
    assert t is not None and t.func is func and _same(t.weight, weight), \
        f"[s9] rewards.{name} = the parent's {func.__name__} at {weight} underneath, got {getattr(t, 'func', None)} at {getattr(t, 'weight', None)}"
    return t


def _step_dt(cfg) -> float:
    return float(cfg.sim.dt) * int(cfg.decimation)


def gene_lin_window(cfg, window_s: float):
    t = _term(cfg, "track_lin_vel_xy", mdp.track_lin_vel_xy_split, 8.3361)
    assert set(t.params) == {"std", "std_stand", "command_name", "cmd_thr", "cref", "fmin"}, f"[s9] track_lin_vel_xy params {sorted(t.params)}"
    t.func = S9.track_lin_vel_xy_split_mean
    t.params["window_s"] = float(window_s)
    n = S9.window_steps(window_s, _step_dt(cfg))
    print(f"[s9] lin_win_s {float(window_s):g}: rewards.track_lin_vel_xy graded on the mean planar velocity error of the last {n} env steps "
          f"({n * _step_dt(cfg):.2f} s); standing still under a command earns what it earned", flush=True)


def gene_yaw_window(cfg, window_s: float):
    a = _term(cfg, "track_ang_vel_z", mdp.track_ang_vel_z_exp_rel, 14.0)
    l2 = _term(cfg, "track_yaw", mdp.track_yaw_err_l2, -30.7727)
    l1 = _term(cfg, "track_yaw_l1", mdp.track_yaw_err_l1, T41["yaw_l1_w"])
    assert set(a.params) == {"command_name", "std", "cref", "fmin"} and set(l2.params) == set(l1.params) == {"command_name"}, \
        f"[s9] the yaw terms' params underneath: {sorted(a.params)}, {sorted(l2.params)}, {sorted(l1.params)}"
    a.func, l2.func, l1.func = S9.track_ang_vel_z_exp_rel_mean, S9.track_yaw_err_l2_mean, S9.track_yaw_err_l1_mean
    for t in (a, l2, l1):
        t.params["window_s"] = float(window_s)
    n = S9.window_steps(window_s, _step_dt(cfg))
    print(f"[s9] yaw_win_s {float(window_s):g}: rewards.track_ang_vel_z / track_yaw / track_yaw_l1 graded on the mean yaw-rate error of the "
          f"last {n} env steps ({n * _step_dt(cfg):.2f} s), one shared window", flush=True)


def _slow(cfg, name: str, base, weight: float, func, scale: float, lever: str):
    t = _term(cfg, name, base, weight)
    assert "slow_scale" not in t.params, f"[s9] rewards.{name} already carries a slow_scale"
    t.func = func
    t.params["slow_scale"] = float(scale)
    t.params.setdefault("command_name", "base_velocity")
    print(f"[s9] {lever} {float(scale):g}: rewards.{name} (w {weight:g}) x {float(scale):g} for a command norm in [0.03, {S9.S9_C_LO:g}], "
          f"back to x1 at {S9.S9_C_HI:g}; x1 at a stand", flush=True)


def study_s9(cfg, lin_win_s=P0["lin_win_s"], yaw_win_s=P0["yaw_win_s"], rate_slow=P0["rate_slow"], energy_slow=P0["energy_slow"],
             caps_slow=P0["caps_slow"], width_slow=P0["width_slow"], adr_wmax=P0["adr_wmax"]):
    """the parent's job (study_s8_sr at sr1_stick_hist_adr's keywords + its handover bank) + the s9 levers. Every keyword at its default =
    the parent's job."""
    lv = {k: _check(k, v) for k, v in dict(lin_win_s=lin_win_s, yaw_win_s=yaw_win_s, rate_slow=rate_slow, energy_slow=energy_slow,
                                             caps_slow=caps_slow, width_slow=width_slow, adr_wmax=adr_wmax).items()}
    opt = dict(SR1)
    if lv["adr_wmax"] >= ADR_OFF:                        # the rule that widens, stopped at w_max (module doc)
        opt.update(adr_rule="quantile", adr_w_max=lv["adr_wmax"])
    study_s8_sr(cfg, **T41, **opt)
    B = cfg.events.reset_pose_bank
    assert B.params["bank"] != BANK and _same(B.params["prob"], 0.5), f"[s9] the trunk's handover bank underneath, got {B.params}"
    B.params["bank"] = BANK
    print(f"[s9] the parent sr1_stick_hist_adr re-applied (s8_t41's levers, stick friction about the L/R mean, ADR over the stick group "
          f"{'at the quantile rule up to w ' + format(lv['adr_wmax'], 'g') if lv['adr_wmax'] >= ADR_OFF else 'as the parent ran it (w stays 0)'}, "
          f"history 5, bank {BANK})", flush=True)
    if lv["lin_win_s"] >= WIN_OFF_S:
        gene_lin_window(cfg, lv["lin_win_s"])
    if lv["yaw_win_s"] >= WIN_OFF_S:
        gene_yaw_window(cfg, lv["yaw_win_s"])
    if not _same(lv["rate_slow"], 1.0):
        _slow(cfg, "action_rate", mdp.action_rate_l2, W_ACTION_RATE, S9.action_rate_l2_slow, lv["rate_slow"], "rate_slow")
    if not _same(lv["energy_slow"], 1.0):
        _slow(cfg, "energy", mdp.energy_cmd_gated, W_ENERGY, S9.energy_cmd_gated_slow, lv["energy_slow"], "energy_slow")
    if not _same(lv["caps_slow"], 1.0):
        _slow(cfg, "feet_force_cap", mdp.contact_forces, W_FORCE_CAP, S9.contact_forces_slow, lv["caps_slow"], "caps_slow")
        _slow(cfg, "knee_torque_cap", mdp.joint_torque_over_limit, W_KNEE_CAP, S9.joint_torque_over_limit_slow, lv["caps_slow"], "caps_slow")
    if not _same(lv["width_slow"], 1.0):
        _slow(cfg, "feet_width_walking", mdp.feet_width_walking, W_WIDTH, S9.feet_width_walking_slow, lv["width_slow"], "width_slow")
    off = [k for k, v in lv.items() if _same(v, P0[k]) or (k.endswith("_win_s") and v < WIN_OFF_S) or (k == "adr_wmax" and v < ADR_OFF)]
    print(f"[s9] levers at the parent's value: {off if off else 'none'}", flush=True)
