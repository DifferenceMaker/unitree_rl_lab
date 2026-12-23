"""line gp, wave gp1 (design of 2026-12-22 afternoon + decisions D1-D2 of 2026-12-23): GOAL-POSE WALK -- the walk told WHERE to stand,
not how fast to go. Design: aspired-isaac-lab scripts/queue/gp1/GP_DESIGN.md; the terms: mdp/gp.py (Isaac Lab) on mdp/gp_core.py (pure
torch, scripts/test_gp_terms.py).

Decisions 2026-12-22: "goal-pose is exactly what homing asks of it"; its own full-body policy warm-started from the walk; no timer
anywhere; the target is the TORSO (camera and arm bases). Decisions 2026-12-23: THIS policy aims at 1 cm / 1 deg true torso error after
the landing (D1); the observed box is only the "stop stepping" edge, enter 3 cm / 2 deg, leave 5 cm / 4 deg (D2); feet planted, no step
after the landing. A torso-offset command on the balance policy is an optional later addition (parked); nothing here depends on it.

Job line (TASK Unitree-H1_2-LM7U = the parent's task; WARMSTART = the PADDED parent, scripts/gp_surgery.py):
    edit_raw '__import__("unitree_rl_lab.tasks.locomotion.robots.h1_2.gp_env_cfg", fromlist=["x"]).study_gp(self)'

study_gp FIRST re-applies the parent's recipe (Rule 36: terms do not travel with a checkpoint): PARENTS[parent] names the gene and its
values (s10_t90 = study_s10 at its eight values; the s11 winner is added there when it exists). Then it swaps the task:
  1. commands.base_velocity   SlewVelocityCommandCfg -> GoalPoseCommandCfg (every field of the parent's cfg copied: the curricula and
                              events that assert or write the term keep working; the velocity ranges, slew and heading are inert)
  2. observations             policy: velocity_commands -> goal_slots (the SAME three columns per history frame) + goal_fine (3 new per
                              frame, 5 frames: 450 -> 465); critic: velocity_commands -> goal_slots (same columns) + goal_fine (3) +
                              goal_privileged (8): 120 -> 131. The new columns meet the padded checkpoint's ZERO first-layer weights.
  3. rewards                  + gp_pose_wide, gp_pose_fine (the dense pose income on the TRUE torso error), gp_steps (per real touchdown
                              inside the observed 0.30 m), gp_touchdown (touchdown speed^2 inside the observed 0.30 m); the parent's 62
                              terms untouched (Rule 26: no term removed or re-weighted at the warm start)
Levers obs_robot / mk_share (2026-12-23, rows gp1_robot / gp1_robot_lidar): obs_robot=1 puts gp_core.OBS_ROBOT under the command's
obs["robot"] (the robot's localiser with AR(1) noise, then the table markers within 1.0 m in mk_share of the segments); at obs_robot=0
no key is added, so every other row's env.yaml is unchanged.
"""
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm

from unitree_rl_lab.tasks.locomotion.mdp import gp as GP
from unitree_rl_lab.tasks.locomotion.mdp import gp_core as GC
from unitree_rl_lab.tasks.locomotion.mdp.lm7j import SlewVelocityCommandCfg

from .s10_env_cfg import study_s10

PARENTS = {
    # name: (gene, its keyword values, milestone, iteration). Values = milestone_checkpoints/<milestone>/overrides.json (read 2026-12-22).
    "s10_t90": (study_s10, dict(step_w=3.1805, lean_w=-3.6879, support_blend=0.2325, rate_slow=0.5675, energy_slow=0.2961,
                                caps_slow=0.8007, yaw_win_s=0.0333, adr_wmax=0.2101), "s10_t90_2026-12-19", 204944),
}
P0 = dict(k_xy=GC.K_XY, k_yaw=GC.K_YAW, p_lead=GC.LEAD["p"], w_wide=2.0, w_fine=4.0, w_step=-1.0, w_td=-2.0, fine_on=1.0, obs_on=1.0,
          reach_xy=GC.REACH_XY, reach_yaw_deg=GC.REACH_YAW_DEG, leave_xy=GC.LEAVE_XY, leave_yaw_deg=GC.LEAVE_YAW_DEG,
          obs_robot=0.0, mk_share=GC.OBS_ROBOT["p_mk"])
RANGE = dict(k_xy=(1.0, 4.0), k_yaw=(1.0, 4.0), p_lead=(0.0, 0.8), w_wide=(0.0, 20.0), w_fine=(0.0, 40.0), w_step=(-10.0, 0.0),
             w_td=(-10.0, 0.0), fine_on=(0.0, 1.0), obs_on=(0.0, 1.0), reach_xy=(0.01, 0.10), reach_yaw_deg=(1.0, 15.0),
             leave_xy=(0.02, 0.15), leave_yaw_deg=(1.5, 20.0), obs_robot=(0.0, 1.0), mk_share=(0.0, 1.0))
SWITCHES = ("fine_on", "obs_on", "obs_robot")
W_OFF = 0.01                           # |w| below this = the term is not added
CMD = "base_velocity"
GP_TERMS = ("gp_pose_wide", "gp_pose_fine", "gp_steps", "gp_touchdown")
GENERATED = "isaaclab.envs.mdp.observations:generated_commands"


def _check(name: str, v) -> float:
    lo, hi = RANGE[name]
    assert lo <= float(v) <= hi, f"[gp] {name} {v} outside [{lo}, {hi}]"
    if name in SWITCHES:
        assert float(v) in (0.0, 1.0), f"[gp] {name} is a switch (0 or 1), got {v}"
    return float(v)


def _func_path(f) -> str:
    return f"{f.__module__}:{f.__name__}"


def _swap_command(cfg, lv) -> None:
    c = getattr(cfg.commands, CMD)
    assert type(c) is SlewVelocityCommandCfg, f"[gp] commands.{CMD} = lm7j's SlewVelocityCommandCfg underneath, got {type(c).__name__}"
    obs = dict(GC.OBS)
    obs["on"] = bool(lv["obs_on"])
    if lv["obs_robot"]:                                    # the robot's two sources (GC.OBS_ROBOT); absent otherwise: no key changes
        obs["robot"] = dict(GC.OBS_ROBOT, p_mk=lv["mk_share"])
    cfg.commands.base_velocity = GP.goal_command_cfg(c, k_xy=lv["k_xy"], k_yaw=lv["k_yaw"], p_lead=lv["p_lead"], fine_on=bool(lv["fine_on"]),
                                                     reach_xy=lv["reach_xy"], reach_yaw_deg=lv["reach_yaw_deg"], leave_xy=lv["leave_xy"],
                                                     leave_yaw_deg=lv["leave_yaw_deg"], obs=obs)
    model = ("OFF (e_obs = e_true)" if not lv["obs_on"] else
             f"the ROBOT's (localiser AR(1) + the markers within 1.0 m in {lv['mk_share']:g} of the segments)" if lv["obs_robot"] else "on")
    print(f"[gp] commands.{CMD}: SlewVelocityCommand -> GoalPoseCommand (K {lv['k_xy']:g} / {lv['k_yaw']:g} per s, lead share "
          f"{lv['p_lead']:g}, observed box (the stop-stepping edge) enter {lv['reach_xy']:g} m / {lv['reach_yaw_deg']:g} deg, leave "
          f"{lv['leave_xy']:g} m / {lv['leave_yaw_deg']:g} deg, fine view {'on' if lv['fine_on'] else 'OFF'}, "
          f"observation model {model}; the parent's ranges / slew / heading fields copied and inert)", flush=True)


def _swap_obs(cfg) -> None:
    for g in ("policy", "critic"):
        grp = getattr(cfg.observations, g)
        t = getattr(grp, "velocity_commands", None)
        assert t is not None and _func_path(t.func) == GENERATED and t.params.get("command_name") == CMD, \
            f"[gp] observations.{g}.velocity_commands = generated_commands({CMD}) underneath, got {t}"
        names = [k for k, v in grp.__dict__.items() if isinstance(v, ObsTerm)]
        assert names[-1] == "velocity_commands", f"[gp] observations.{g}: velocity_commands must be the LAST term (the padded columns), got {names}"
        for k in ("goal_slots", "goal_fine", "goal_privileged"):
            assert getattr(grp, k, None) is None, f"[gp] observations.{g}.{k} exists underneath"
        grp.velocity_commands = None
    P, Cr = cfg.observations.policy, cfg.observations.critic
    p = {"command_name": CMD}
    P.goal_slots = ObsTerm(func=GP.goal_slots, params=p)
    P.goal_fine = ObsTerm(func=GP.goal_fine, params=p)
    Cr.goal_slots = ObsTerm(func=GP.goal_slots, params=p)
    Cr.goal_fine = ObsTerm(func=GP.goal_fine, params=p)
    Cr.goal_privileged = ObsTerm(func=GP.goal_privileged, params=p)
    print("[gp] observations: policy velocity_commands -> goal_slots (same 3 columns per frame) + goal_fine (3 new per frame, 5 frames: "
          "450 -> 465 inputs); critic velocity_commands -> goal_slots + goal_fine (3) + goal_privileged (8, no time): 120 -> 131", flush=True)


def _add_rewards(cfg, lv) -> None:
    R = cfg.rewards
    for k in GP_TERMS:
        assert getattr(R, k, None) is None, f"[gp] rewards.{k} exists underneath"
    p = {"command_name": CMD}
    R.gp_pose_wide = RewTerm(func=GP.gp_pose_wide, weight=lv["w_wide"], params=p)
    R.gp_pose_fine = RewTerm(func=GP.gp_pose_fine, weight=lv["w_fine"], params=p)
    # one degree is priced like one centimetre (SIG_WIDE = 4 cm / 4 deg, SIG_FINE = 2 cm / 2 deg): the same numbers at x cm or x deg
    r = {x: lv["w_wide"] * GC.math.exp(-(x / 100 / GC.SIG_WIDE[0]) ** 2) + lv["w_fine"] * GC.math.exp(-(x / 100 / GC.SIG_FINE[0]) ** 2)
         for x in (0, 1, 2, 3, 4, 6)}
    print(f"[gp] rewards: + gp_pose_wide {lv['w_wide']:g} x S k(e; {GC.SIG_WIDE[0]:g} m, {GC.math.degrees(GC.SIG_WIDE[1]):g} deg) + "
          f"gp_pose_fine {lv['w_fine']:g} x S k(e; {GC.SIG_FINE[0]:g} m, {GC.math.degrees(GC.SIG_FINE[1]):g} deg) per s on the TRUE torso "
          f"error; standing income at x cm or x deg: " + ", ".join(f"{x} {v:.2f}" for x, v in r.items()) + " /s", flush=True)
    if lv["w_step"] <= -W_OFF:
        R.gp_steps = RewTerm(func=GP.gp_steps, weight=lv["w_step"], params={"command_name": CMD, "zone": GC.ZONE})
    if lv["w_td"] <= -W_OFF:
        R.gp_touchdown = RewTerm(func=GP.gp_touchdown, weight=lv["w_td"], params={"command_name": CMD, "zone": GC.ZONE})
    print(f"[gp] rewards: + gp_steps {lv['w_step']:g} per real touchdown, + gp_touchdown {lv['w_td']:g} x (the foot's downward speed)^2 per "
          f"touchdown, both while the OBSERVED distance is below {GC.ZONE:g} m (a 0.4 m/s touchdown {lv['w_td'] * 0.16:.2f}, 0.8 m/s "
          f"{lv['w_td'] * 0.64:.2f})", flush=True)


def study_gp(cfg, parent="s10_t90", k_xy=P0["k_xy"], k_yaw=P0["k_yaw"], p_lead=P0["p_lead"], w_wide=P0["w_wide"], w_fine=P0["w_fine"],
             w_step=P0["w_step"], w_td=P0["w_td"], fine_on=P0["fine_on"], obs_on=P0["obs_on"], reach_xy=P0["reach_xy"],
             reach_yaw_deg=P0["reach_yaw_deg"], leave_xy=P0["leave_xy"], leave_yaw_deg=P0["leave_yaw_deg"], obs_robot=P0["obs_robot"],
             mk_share=P0["mk_share"]):
    """the parent's job (PARENTS[parent]) with the task swapped to the goal pose (module doc). obs_robot = 1: the robot's two-source
    goal error (gp_core.OBS_ROBOT) instead of OBS's model; mk_share = the share of segments whose markers take over (0 = no markers)"""
    assert parent in PARENTS, f"[gp] unknown parent {parent}; known {sorted(PARENTS)}"
    lv = {k: _check(k, v) for k, v in dict(k_xy=k_xy, k_yaw=k_yaw, p_lead=p_lead, w_wide=w_wide, w_fine=w_fine, w_step=w_step, w_td=w_td,
                                             fine_on=fine_on, obs_on=obs_on, reach_xy=reach_xy, reach_yaw_deg=reach_yaw_deg,
                                             leave_xy=leave_xy, leave_yaw_deg=leave_yaw_deg, obs_robot=obs_robot,
                                             mk_share=mk_share).items()}
    assert lv["leave_xy"] > lv["reach_xy"] and lv["leave_yaw_deg"] > lv["reach_yaw_deg"], \
        f"[gp] the observed box's leave edge ({lv['leave_xy']:g} m, {lv['leave_yaw_deg']:g} deg) must lie beyond its enter edge " \
        f"({lv['reach_xy']:g} m, {lv['reach_yaw_deg']:g} deg)"
    assert not lv["obs_robot"] or lv["obs_on"], "[gp] obs_robot=1 needs the observation model on (obs_on=1)"
    assert lv["obs_robot"] or abs(lv["mk_share"] - P0["mk_share"]) <= 1e-9, \
        f"[gp] mk_share {lv['mk_share']:g} without obs_robot=1 would change nothing (it belongs to the robot's model)"
    gene, values, milestone, it = PARENTS[parent]
    gene(cfg, **values)
    print(f"[gp] the parent {parent} ({milestone} @{it}) re-applied: {gene.__name__} with "
          f"{', '.join(f'{k} {v:g}' for k, v in values.items())}", flush=True)
    assert not getattr(cfg, "is_finite_horizon", False), "[gp] the episode must be infinite-horizon: its time-out is bootstrapped"
    assert getattr(cfg.terminations.time_out, "time_out", False), "[gp] terminations.time_out must be flagged time_out (bootstrapped)"
    _swap_command(cfg, lv)
    _swap_obs(cfg)
    _add_rewards(cfg, lv)
    print(f"[gp] levers: {', '.join(f'{k} {v:g}' for k, v in lv.items())} (at P0: {', '.join(k for k in lv if abs(lv[k] - P0[k]) <= 1e-9) or 'none'})",
          flush=True)
