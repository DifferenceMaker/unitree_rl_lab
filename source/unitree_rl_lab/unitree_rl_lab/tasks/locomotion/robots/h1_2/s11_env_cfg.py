"""study s11 (2026-12-22): STOP WITHOUT A HELD LEAN OR A LATE CATCH, AND SOFTER STEPS -- then a short, repeatable run-out; everything s10
achieved kept. Design: S11_DESIGN.md (drafted in unitree_rl_lab-ik logs/s11_scaffold_2026-12-22/), space space_s11.yaml (draft, same folder),
exam rows S11_EXAM_ROWS.md (unitree_mujoco mujoco_sim/logs/s11_exam_rows_2026-12-22/, Test 10 = `exam.sh --exam 6 --stops`).

PARENT = s10_t90 (s10_t90_2026-12-19 @204944; robot 2026-12-21: 113 of 113 walk-test steps) = study_s10 at its eight values, warm-started
from s9_t33. study_s11 FIRST re-applies that recipe (Rule 36: terms do not travel with a checkpoint) through s10_env_cfg.study_s10 with the
parent's eight values, so study_s11 with every keyword at its default builds the parent's job exactly (lineage: the smoke's env.yaml
against the milestone's, key for key).

THE TRAINING STOP IS NOT THE ROBOT'S STOP. The robot, the walk test and the exam send a STEP to zero (walk_test.py: "steps, not ramps"); the
parent's training command is lm7j's SlewVelocityCommand, whose deceleration the slew_dec curriculum ramped down to 0.5 m/s^2 (lm7j_stopramp,
2026-11-02). So every training stop is a ramp of v / 0.5 seconds (0.50 m/s: 1.0 s) and the observed command never jumps to zero, and the
trained run-out is about v^2 / (2 x 0.5): 0.30 -> 0.09 m (robot 0.09), 0.50 -> 0.25 m (robot 0.33).

LEVERS (default = the parent, nothing touched; mechanisms and worked numbers: mdp/s11.py and S11_DESIGN.md):
  stop_dec        the slew_dec curriculum re-ramped from the parent's (0.5, 0.5, 1.0) to (d, d, 2d) m/s^2 (m/s^2, rad/s^2), flat through the
                  300-it critic warm-up, then linear over STOP_RAMP_IT iterations. 0.5 = the parent; 5.0 = a 0.50 m/s stop in 0.10 s
                  (5 env steps, the actor's history length): a near-step stop, as the robot gets.   exam: stop_runout_s, stop_lifts, stop_com_hold_s
  com_hold_w      + rewards.s11_com_hold (mdp/s11.com_hold_stop): com_hold_w per metre and second of the CoM's offset from the parent's
                  quiet stand beyond 0.035 m, both feet down in a held stance, at a zero command (negative)       exam: stop_com_hold_s, stop_lean_hold_s
  capture_w       + rewards.s11_capture (mdp/s11.capture_step): capture_w per metre of that hinge a real touchdown at a zero command removes
                  (at most 0.10 m per touchdown: <= 2.0 at the top, below a zero-command step's 3.98 cost; not farmable)  exam: stop_lifts, stop_com_hold_s
  stance_nominal  feet_width_hold_standing's anchor blended from the width the robot stopped at (0 = the parent) to the hand-over stand's
                  0.32 m (1 = s7's 'nominal'): lm7h's "stop in the hand-over pose"                               exam: q_rest_width_cm (Exam #6)
  force_cap_x     feet_force_cap's weight x force_cap_x (the parent -0.0162 per N over 1000 N, x0.8007 in the slow band)
                                                                                                  exam: soft_back_impact_bw, soft_back_az; guard stop_catch_knee_nm
  land_speed_w    + rewards.s11_touchdown_speed (mdp/s11.touchdown_speed): land_speed_w per (m/s)^2 of a foot's downward speed 20 ms before
                  its contact, per landing (negative)                                      exam: soft_back_az, soft_back_impact_bw, stop_catch_knee_nm
  energy_slow     s10's lever re-opened UPWARD from the parent's 0.2961: energy (w -0.01, x0.5 under a command) x energy_slow inside the
                  slow band (|c| 0.03-0.25, back to x1 at 0.40; the back walk at -0.30 runs at x0.53 on the parent). Bible Rule 38: energy
                  at -0.01 made the steps "so smooth and much softer" on the robot (three confirmations). 1.0 = no slow-band discount.
                                                                   exam: soft_back_az, soft_back_impact_bw; guard lean_keep (low_lean_rise_deg)
FROZEN at the parent's value: the other seven s10 levers (s10's aims are kept by the space's constraints and J's s10 terms, not re-searched).
"""
from isaaclab.managers import RewardTermCfg as RewTerm

from unitree_rl_lab.tasks.locomotion import mdp
from unitree_rl_lab.tasks.locomotion.mdp import s9 as S9
from unitree_rl_lab.tasks.locomotion.mdp import s11 as S11

from .s10_env_cfg import study_s10

S11_PARENT = "s10_t90"
PARENT = dict(milestone="s10_t90_2026-12-19", it=204944,
              levers=dict(step_w=3.1805, lean_w=-3.6879, support_blend=0.2325, rate_slow=0.5675, energy_slow=0.2961, caps_slow=0.8007,
                          yaw_win_s=0.0333, adr_wmax=0.2101))   # = milestone_checkpoints/s10_t90_2026-12-19/overrides.json (read 2026-12-22)
# P0 is a literal (the study driver reads it); every centre = the parent (no term added, nothing changed)
P0 = dict(stop_dec=0.5, com_hold_w=0.0, capture_w=0.0, stance_nominal=0.0, force_cap_x=1.0, land_speed_w=0.0, energy_slow=0.2961)
RANGE = dict(stop_dec=(0.5, 5.0), com_hold_w=(-100.0, 0.0), capture_w=(0.0, 20.0), stance_nominal=(0.0, 1.0), force_cap_x=(1.0, 4.0),
             land_speed_w=(-1.0, 0.0), energy_slow=(0.2961, 1.0))
# force_cap_x and land_speed_w tops sized on the smokes (2026-12-22): feet_force_cap x3 cost -1.2 to -2.1 /s, s11_touchdown_speed at -2 -4.2 /s
# (time-averaged, from Episode_Reward / alive x 30): each softness lever's top adds about -2 to -2.7 /s (alive pays 30 /s)
REOPENED = ("energy_slow",)            # s10 levers s11 re-opens: applied by study_s10 at the lever's value (P0 = the parent's, asserted)
DEC_PARENT = (0.5, 0.5, 1.0)           # the parent's slew_dec curriculum end point (dec_to), m/s^2, m/s^2, rad/s^2
DEC_PARENT_RAMP = dict(dec_from=(1.0, 1.0, 2.0), dec_to=DEC_PARENT, start_step=3208632, ramp_steps=48000)   # the parent's env.yaml
WARMUP_IT, STOP_RAMP_IT, STEPS_PER_IT = 300, 1000, 24    # the ramp: flat through the critic warm-up, then 1000 it linear
DEC_OFF = 1e-6                         # |stop_dec - 0.5| below this = the parent's curriculum untouched
W_OFF = 0.01                           # |com_hold_w|, |capture_w|, |land_speed_w| below this = no term added
BLEND_OFF = 0.005                      # stance_nominal below this = the parent's width hold untouched
X_OFF = 0.005                          # force_cap_x below 1 + this = the parent's feet_force_cap untouched
FORCE_CAP_W = -0.0162                  # the parent's feet_force_cap weight (asserted)
WIDTH_HOLD = dict(weight=3.0, std=0.03)   # the parent's feet_width_hold_standing (asserted)
TERM_HOLD, TERM_CAPTURE, TERM_TD = "s11_com_hold", "s11_capture", "s11_touchdown_speed"


assert all(abs(P0[k] - PARENT["levers"][k]) <= 1e-9 for k in REOPENED), "[s11] P0's re-opened s10 centres are not the parent's"


def _same(a, b) -> bool:
    return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b)))


def _check(name: str, v) -> float:
    lo, hi = RANGE[name]
    assert lo <= float(v) <= hi, f"[s11] {name} {v} outside [{lo}, {hi}]"
    return float(v)


def ramp_ticks(parent_it: int = PARENT["it"]) -> tuple:
    """(start_step, ramp_steps) in absolute common_step_counter ticks: --resume_curriculum sets the counter to parent_it x 24, so the ramp
    starts after the critic warm-up and ends STOP_RAMP_IT iterations later"""
    return (int(parent_it) + WARMUP_IT) * STEPS_PER_IT, STOP_RAMP_IT * STEPS_PER_IT


def gene_stop_dec(cfg, d: float):
    C = getattr(cfg.curriculum, "slew_dec", None)
    assert C is not None and C.func is mdp.slew_dec_ramp, f"[s11] curriculum.slew_dec = lm7j's slew_dec_ramp underneath, got {C}"
    got = {k: (tuple(float(x) for x in C.params[k]) if isinstance(v, tuple) else int(C.params[k])) for k, v in DEC_PARENT_RAMP.items()}
    assert got == DEC_PARENT_RAMP, f"[s11] the parent's slew_dec ramp underneath {DEC_PARENT_RAMP}, got {got}"
    s0, n = ramp_ticks()
    C.params.update(dec_from=DEC_PARENT, dec_to=(float(d), float(d), 2.0 * float(d)), start_step=s0, ramp_steps=n)
    print(f"[s11] stop_dec {float(d):g}: the slew command's deceleration {DEC_PARENT} -> ({float(d):g}, {float(d):g}, {2 * float(d):g}) m/s^2 "
          f"over it {s0 // STEPS_PER_IT} -> {(s0 + n) // STEPS_PER_IT} (ticks {s0} -> {s0 + n}); a 0.50 m/s stop then takes {0.5 / float(d):.2f} s "
          f"(the parent {0.5 / DEC_PARENT[0]:.2f} s), trained run-out ~v^2 / 2d = {0.25 / (2 * float(d)):.3f} m (the parent "
          f"{0.25 / (2 * DEC_PARENT[0]):.3f})", flush=True)


def gene_com_hold(cfg, weight: float):
    assert getattr(cfg.rewards, TERM_HOLD, None) is None, f"[s11] rewards.{TERM_HOLD} exists underneath"
    setattr(cfg.rewards, TERM_HOLD, RewTerm(func=S11.com_hold_stop, weight=float(weight),
                                            params={"x0": S11.S11_X0, "allow": S11.S11_ALLOW_M, "cap": S11.S11_HOLD_CAP_M}))
    print(f"[s11] com_hold_w {float(weight):g}: + rewards.{TERM_HOLD}, {float(weight):g} per m and s of |CoM - ankle midpoint - "
          f"({S11.S11_X0:g}, 0)| beyond {S11.S11_ALLOW_M:g} m, both feet down x s10's stance weight, at a zero command (the robot's "
          f"+0.50 hold, 0.073 m: {float(weight) * (0.073 - S11.S11_ALLOW_M):.2f} /s)", flush=True)


def gene_capture(cfg, weight: float):
    assert getattr(cfg.rewards, TERM_CAPTURE, None) is None, f"[s11] rewards.{TERM_CAPTURE} exists underneath"
    setattr(cfg.rewards, TERM_CAPTURE, RewTerm(func=S11.capture_step, weight=float(weight),
                                               params={"x0": S11.S11_X0, "allow": S11.S11_ALLOW_M, "cap": S11.S11_CAPTURE_CAP_M}))
    print(f"[s11] capture_w {float(weight):g}: + rewards.{TERM_CAPTURE}, {float(weight):g} per m of the CoM hinge a real touchdown at a zero "
          f"command removes (at most {float(weight) * S11.S11_CAPTURE_CAP_M:.2f} per touchdown)", flush=True)


def gene_stance_nominal(cfg, blend: float):
    R = cfg.rewards
    t = R.feet_width_hold_standing
    assert t.func is mdp.feet_width_hold_standing and _same(t.weight, WIDTH_HOLD["weight"]) and _same(t.params["std"], WIDTH_HOLD["std"]), \
        f"[s11] lm7j's feet_width_hold_standing {WIDTH_HOLD} underneath, got {t.func}, {t.weight}, {t.params}"
    ns = [list(x) for x in R.foot_stance_tracking.params["nominal_stand"]]
    assert ns == [list(x) for x in mdp.S7_NOMINAL_STAND], f"[s11] foot_stance_tracking nominal_stand {ns} underneath"
    t.func = S11.feet_width_hold_blend
    t.params.update(target=round(ns[0][1] - ns[1][1], 6), blend=float(blend))    # 0.16 - (-0.16) = 0.32 m
    print(f"[s11] stance_nominal {float(blend):g}: feet_width_hold_standing anchored at (1 - {float(blend):g}) x the width at the stop + "
          f"{float(blend):g} x {t.params['target']} m (the hand-over stand)", flush=True)


def gene_force_cap(cfg, x: float):
    t = cfg.rewards.feet_force_cap
    assert t.func is S9.contact_forces_slow and _same(t.weight, FORCE_CAP_W), \
        f"[s11] the parent's feet_force_cap (s9.contact_forces_slow at {FORCE_CAP_W}) underneath, got {t.func}, {t.weight}"
    t.weight = FORCE_CAP_W * float(x)
    print(f"[s11] force_cap_x {float(x):g}: feet_force_cap {FORCE_CAP_W:g} -> {t.weight:.5g} per N over {t.params['threshold']:g} N "
          f"(a 4.5 BW landing over three env steps: {-0.924 * float(x):.2f} per touchdown, the parent -0.92)", flush=True)


def gene_touchdown_speed(cfg, weight: float):
    assert getattr(cfg.rewards, TERM_TD, None) is None, f"[s11] rewards.{TERM_TD} exists underneath"
    setattr(cfg.rewards, TERM_TD, RewTerm(func=S11.touchdown_speed, weight=float(weight), params={"vz_cap": S11.S11_VZ_CAP}))
    print(f"[s11] land_speed_w {float(weight):g}: + rewards.{TERM_TD}, {float(weight):g} per (m/s)^2 of a foot's downward speed 20 ms "
          f"before its contact, per landing (0.4 m/s: {float(weight) * 0.16:.2f}, 0.2 m/s: {float(weight) * 0.04:.2f})", flush=True)


def study_s11(cfg, stop_dec=P0["stop_dec"], com_hold_w=P0["com_hold_w"], capture_w=P0["capture_w"], stance_nominal=P0["stance_nominal"],
              force_cap_x=P0["force_cap_x"], land_speed_w=P0["land_speed_w"], energy_slow=P0["energy_slow"]):
    """the parent's job (study_s10 at s10_t90's eight values, the re-opened ones at the lever's value) + the s11 levers. Every keyword at
    its default = the parent's job."""
    lv = {k: _check(k, v) for k, v in dict(stop_dec=stop_dec, com_hold_w=com_hold_w, capture_w=capture_w, stance_nominal=stance_nominal,
                                             force_cap_x=force_cap_x, land_speed_w=land_speed_w, energy_slow=energy_slow).items()}
    s10_levers = dict(PARENT["levers"])
    s10_levers.update({k: lv[k] for k in REOPENED})      # s10's own mechanism (s9's slow-band energy), applied at the lever's value
    study_s10(cfg, **s10_levers)
    print(f"[s11] the parent {S11_PARENT} ({PARENT['milestone']} @{PARENT['it']}) re-applied: study_s10 with "
          f"{', '.join(f'{k} {v:g}' for k, v in s10_levers.items())}", flush=True)
    on = [k for k in REOPENED if not _same(lv[k], P0[k])]
    if abs(lv["stop_dec"] - P0["stop_dec"]) > DEC_OFF:
        gene_stop_dec(cfg, lv["stop_dec"]); on.append("stop_dec")
    if lv["com_hold_w"] <= -W_OFF:
        gene_com_hold(cfg, lv["com_hold_w"]); on.append("com_hold_w")
    if lv["capture_w"] >= W_OFF:
        gene_capture(cfg, lv["capture_w"]); on.append("capture_w")
    if lv["stance_nominal"] >= BLEND_OFF:
        gene_stance_nominal(cfg, lv["stance_nominal"]); on.append("stance_nominal")
    if lv["force_cap_x"] >= 1.0 + X_OFF:
        gene_force_cap(cfg, lv["force_cap_x"]); on.append("force_cap_x")
    if lv["land_speed_w"] <= -W_OFF:
        gene_touchdown_speed(cfg, lv["land_speed_w"]); on.append("land_speed_w")
    print(f"[s11] levers at the parent's value: {[k for k in lv if k not in on] or 'none'}", flush=True)
