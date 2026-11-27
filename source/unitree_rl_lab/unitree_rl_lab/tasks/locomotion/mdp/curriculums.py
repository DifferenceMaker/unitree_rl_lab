from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def episode_boundary_due(env: ManagerBasedRLEnv, key: str) -> bool:
    """True on the FIRST call at or after each episode boundary (common_step_counter a multiple of max_episode_length), once per
    boundary per key. Replaces the exact-step test `common_step_counter % max_episode_length == 0` (2026-11-27, s6 seed 7).

    The bug it fixes: Isaac Lab runs the curriculum only on steps where at least one env resets (ManagerBasedRLEnv.step:
    `if len(reset_env_ids) > 0`). When almost every episode ends by time-out, each env resets at a FIXED phase of the episode, set
    once by rsl_rl's random initial episode length (init_at_random_ep_len=True). If no env happens to sit on the boundary's phase, the
    exact-step test is never evaluated on a boundary step and every ladder using it stays at its first level for the whole run.
    Chance per run (N envs, T steps per episode): (1 - 1/T)^N ~ exp(-N/T) = exp(-8192 / 3000) = 6.5 %. s6 seed 7 (cover and surgical
    alike) kept enc_ladder at 0.015 and track_std at 0.15 for all 4000 iterations, with no ladder check in its log.

    Wherever an env does reset on the boundary step, this fires on that same step, so a run whose old trigger worked trains exactly
    as before; otherwise it fires on the first reset after the boundary. `key` keeps separate ladders independent."""
    T = int(env.max_episode_length)
    step = int(env.common_step_counter)
    nxt = getattr(env, "_boundary_next", None)
    if nxt is None:
        nxt = env._boundary_next = {}
    if key not in nxt:
        nxt[key] = -(-step // T) * T                # the first boundary at or after this ladder's first call
    if step >= nxt[key]:
        nxt[key] = (step // T + 1) * T              # the next boundary strictly after this step
        return True
    return False


def lin_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_lin_vel_xy",
    gate_frac: float = 0.8,
) -> torch.Tensor:
    # gate_frac (lm4b, 2026-08-14): the episode sum is normalized by MAX episode
    # length, so the gate couples tracking quality WITH survival — a perfect
    # tracker dying at 40% of the episode reads 0.4*weight and can never clear
    # 0.8. Default 0.8 preserves upstream (unitree h1/g1/go2) behavior; the lm4b
    # trunk runs 0.5 (fires at genuinely-decent quality once survival is high).
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s

    if episode_boundary_due(env, f"lin_vel_cmd_levels:{reward_term_name}"):
        if reward > reward_term.weight * gate_frac:
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
            ranges.lin_vel_x = torch.clamp(
                torch.tensor(ranges.lin_vel_x, device=env.device) + delta_command,
                limit_ranges.lin_vel_x[0],
                limit_ranges.lin_vel_x[1],
            ).tolist()
            ranges.lin_vel_y = torch.clamp(
                torch.tensor(ranges.lin_vel_y, device=env.device) + delta_command,
                limit_ranges.lin_vel_y[0],
                limit_ranges.lin_vel_y[1],
            ).tolist()

    return torch.tensor(ranges.lin_vel_x[1], device=env.device)


def ang_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_ang_vel_z",
    gate_frac: float = 0.8,
) -> torch.Tensor:
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s

    if episode_boundary_due(env, f"ang_vel_cmd_levels:{reward_term_name}"):
        if reward > reward_term.weight * gate_frac:
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
            ranges.ang_vel_z = torch.clamp(
                torch.tensor(ranges.ang_vel_z, device=env.device) + delta_command,
                limit_ranges.ang_vel_z[0],
                limit_ranges.ang_vel_z[1],
            ).tolist()

    return torch.tensor(ranges.ang_vel_z[1], device=env.device)


def push_velocity_curriculum(
    env: "ManagerBasedRLEnv",
    env_ids: "Sequence[int]",
    event_term_name: str = "push_robot",
    warmup_steps: int = 6000,
    hold_steps: int = 5000,
    levels: tuple = (0.30, 0.51, 0.72, 0.94, 1.15, 1.36, 1.57, 1.79, 2.00),
) -> "torch.Tensor":
    """Stepwise push velocity curriculum.
 
    Holds at levels[0] for `warmup_steps`, then advances one level every
    `hold_steps`. Once the highest level is reached, stays there.
 
    All thresholds are in env.common_step_counter ticks.
    With num_steps_per_env=24, 1 PPO iteration = 24 ticks.
    Defaults: 6000 warmup steps (~250 iters), 5000 hold steps per level
    (~208 iters/level), 9 levels = ~1900 iters total to reach 2.0 m/s.
 
    Returns the current push velocity (x-axis upper bound) for logging.
    """
    step = env.common_step_counter
 
    if step < warmup_steps:
        target_vel = float(levels[0])
    else:
        # How many holds have elapsed since warmup ended
        levels_advanced = (step - warmup_steps) // hold_steps
        level_idx = min(int(levels_advanced), len(levels) - 1)
        target_vel = float(levels[level_idx])
 
    event_term = env.event_manager.get_term_cfg(event_term_name)
    event_term.params["velocity_range"] = {
        "x": (-target_vel, target_vel),
        "y": (-target_vel, target_vel),
    }
 
    return torch.tensor(target_vel, device=env.device)


def add_hand_payload_curriculum(
    env: "ManagerBasedRLEnv",
    env_ids: "Sequence[int]",
    event_term_name: str = "add_hand_payload",
    warmup_steps: int = 6000,
    hold_steps: int = 5000,
    levels: tuple = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0),
) -> "torch.Tensor":
    """Stepwise ramp of the hand-payload UPPER mass bound (kg), mirroring
    push_velocity_curriculum. The add_hand_payload event samples mass ~
    U(0, current_max) each reset; this ramps current_max from levels[0] up one
    level every hold_steps after warmup. Lets a warmstart ease into heavy payloads
    instead of seeing the full [0, max] from iter 0 (the p8 flat-[0,5] run diverged).

    Default-inert: NOT wired into the base CurriculumCfg; a job attaches it via
    edit_raw (adds add_hand_payload first, then this CurrTerm). Returns the current
    upper-bound mass (kg) for logging.
    """
    step = env.common_step_counter
    if step < warmup_steps:
        target = float(levels[0])
    else:
        level_idx = min(int((step - warmup_steps) // hold_steps), len(levels) - 1)
        target = float(levels[level_idx])

    event_term = env.event_manager.get_term_cfg(event_term_name)
    event_term.params["mass_distribution_params"] = (0.0, target)

    return torch.tensor(target, device=env.device)

# ============================================================
# ADDITIONS to curriculums.py for arm curriculum (option I).
# Append these to the existing curriculums.py — do NOT replace the file.
# ============================================================


def arm_amplitude_curriculum(
    env: "ManagerBasedRLEnv",
    env_ids: "Sequence[int]",
    command_term_name: str = "arm_pose_command",
    warmup_steps: int = 6000,
    hold_steps: int = 8000,
    amplitude_levels: tuple = (0.05, 0.10, 0.20, 0.35, 0.50, 0.70),
    resample_period_levels: tuple = (4.0, 4.0, 3.0, 2.0, 1.5, 1.0),
) -> "torch.Tensor":
    """Stepwise arm amplitude + resample period curriculum.

    Holds at level 0 for `warmup_steps` (~250 iters at 4096 envs with
    24 steps/iter), then advances one level every `hold_steps`.

    Each level configures both:
      - amplitude: max deviation in radians from default joint position
        (e.g., 0.05 ~ 3 degrees, 0.70 ~ 40 degrees)
      - resample_period_s: how often the target changes (lower = more
        continuous motion, higher = more held poses)

    The two arrays must be the same length. Levels progress together —
    higher amplitude pairs with shorter resample period, simulating
    increasingly demanding arm motion.

    Returns the current amplitude (rad) for logging.
    """
    if len(amplitude_levels) != len(resample_period_levels):
        raise ValueError(
            f"amplitude_levels and resample_period_levels must have the "
            f"same length. Got {len(amplitude_levels)} and "
            f"{len(resample_period_levels)}."
        )

    step = env.common_step_counter

    if step < warmup_steps:
        level_idx = 0
    else:
        levels_advanced = (step - warmup_steps) // hold_steps
        level_idx = min(int(levels_advanced), len(amplitude_levels) - 1)

    target_amplitude = float(amplitude_levels[level_idx])
    target_period = float(resample_period_levels[level_idx])

    # Update the command term's cfg in place. The command term reads these
    # values every step in _update_command and _resample_command.
    command_term = env.command_manager.get_term(command_term_name)
    command_term.cfg.amplitude = target_amplitude
    command_term.cfg.resample_period_s = target_period

    return torch.tensor(target_amplitude, device=env.device)


"""Curriculum for option (ii) Phase 1.

Append to mdp/curriculums.py.

Replaces arm_amplitude_curriculum from option (i). Different mechanism
(amplitude defines a static-per-episode disturbance, not a moving target).
Same structural pattern: stepwise level advancement based on env_step
counter.
"""
def arm_pose_curriculum_phase1(
    env: "ManagerBasedRLEnv",
    env_ids: "Sequence[int]",
    command_term_name: str = "arm_pose_command",
    warmup_steps: int = 6000,
    hold_steps: int = 24000,
    amplitude_levels: tuple = (0.0, 0.5, 1.0, 1.5),
) -> "torch.Tensor":
    """Phase 1 curriculum: bilateral shoulder_pitch amplitude ramps over training.

    Levels (Phase 1 — pitch only):
        0: amplitude=0.0  — arms at default (warmstart sanity check)
        1: amplitude=0.5  — small forward/backward pitch (~30 degrees)
        2: amplitude=1.0  — medium pitch (~60 degrees)
        3: amplitude=1.5  — large pitch — may hit upper joint limit at +0.4+1.5=1.9

    Default warmup_steps=6000 (~250 iters at 4096 envs).
    Default hold_steps=75000 (~3125 iters at 4096 envs) per level — generous
    convergence time per level, per user preference.

    Returns the current amplitude (rad) for logging.
    """
    step = env.common_step_counter

    if step < warmup_steps:
        level_idx = 0
    else:
        levels_advanced = (step - warmup_steps) // hold_steps
        level_idx = min(int(levels_advanced), len(amplitude_levels) - 1)

    target_amplitude = float(amplitude_levels[level_idx])

    # Update the command term's cfg in place. _resample_command reads this
    # at episode reset.
    command_term = env.command_manager.get_term(command_term_name)
    command_term.cfg.amplitude = target_amplitude

    return torch.tensor(target_amplitude, device=env.device)
"""Curriculum for option (ii) Phase 2.

Append to mdp/curriculums.py.

Phase 2 keeps shoulder_pitch amplitude fixed (at Phase 1 final value)
and ramps shoulder_roll amplitude across levels. Same stepwise pattern
as Phase 1, same iter-per-level math.
"""


def arm_pose_curriculum_phase2(
    env: "ManagerBasedRLEnv",
    env_ids: "Sequence[int]",
    command_term_name: str = "arm_pose_command",
    warmup_steps: int = 6000,
    hold_steps: int = 24000,
    pitch_amplitude: float = 1.5,
    roll_amplitude_levels: tuple = (0.0, 0.3, 0.6, 1.0),
) -> "torch.Tensor":
    """Phase 2: pitch fixed, roll amplitude ramps stepwise.

    Levels (Phase 2):
        0 (warmup): roll=0.0  — just pitch (verify Phase 1 policy works)
        1: roll=0.3  — small bilateral spread (~17°)
        2: roll=0.6  — medium spread (~34°)
        3: roll=1.0  — large spread (~57°)

    Default hold_steps=24000 (~1000 iters per level).
    Curriculum traverses in ~3250 iters from run start.

    Returns the current roll amplitude (rad) for logging.
    """
    step = env.common_step_counter

    if step < warmup_steps:
        level_idx = 0
    else:
        levels_advanced = (step - warmup_steps) // hold_steps
        level_idx = min(int(levels_advanced), len(roll_amplitude_levels) - 1)

    target_roll = float(roll_amplitude_levels[level_idx])

    command_term = env.command_manager.get_term(command_term_name)
    command_term.cfg.pitch_amplitude = pitch_amplitude   # stays constant
    command_term.cfg.roll_amplitude = target_roll

    return torch.tensor(target_roll, device=env.device)
"""Curriculum for option (ii) Phase 3.

Append to mdp/curriculums.py.

Phase 3 keeps shoulder_pitch and shoulder_roll amplitudes fixed at
Phase 2 max values and ramps elbow_pitch amplitude across levels.
"""


def arm_pose_curriculum_phase3(
    env: "ManagerBasedRLEnv",
    env_ids: "Sequence[int]",
    command_term_name: str = "arm_pose_command",
    warmup_steps: int = 6000,
    hold_steps: int = 24000,
    pitch_amplitude: float = 1.5,
    roll_amplitude: float = 1.0,
    elbow_amplitude_levels: tuple = (0.0, 0.5, 1.0, 1.5),
) -> "torch.Tensor":
    """Phase 3: pitch + roll fixed, elbow amplitude ramps stepwise.

    Levels (Phase 3):
        0 (warmup): elbow=0.0  — Phase 2 baseline (no elbow bend)
        1: elbow=0.5  — moderate bend (~29 deg from default)
        2: elbow=1.0  — stronger bend (~57 deg)
        3: elbow=1.5  — significant bend (~86 deg, arm folded inward)

    Conservative cap at 1.5 leaves headroom from upper joint limit
    (default 0.3 + 1.5 = 1.8 < 3.18 limit).

    Default hold_steps=24000 (~1000 iters per level).

    Returns the current elbow amplitude (rad) for logging.
    """
    step = env.common_step_counter

    if step < warmup_steps:
        level_idx = 0
    else:
        levels_advanced = (step - warmup_steps) // hold_steps
        level_idx = min(int(levels_advanced), len(elbow_amplitude_levels) - 1)

    target_elbow = float(elbow_amplitude_levels[level_idx])

    command_term = env.command_manager.get_term(command_term_name)
    command_term.cfg.pitch_amplitude = pitch_amplitude  # constant
    command_term.cfg.roll_amplitude = roll_amplitude    # constant
    command_term.cfg.elbow_amplitude = target_elbow

    return torch.tensor(target_elbow, device=env.device)
"""Curriculum for option (ii) Phase 4.

Append to mdp/curriculums.py.

Phase 4 keeps the three held-pose amplitudes fixed at Phase 3 max
values and ramps wobble_amplitude across levels. Wobble is a small
sinusoidal motion on top of the held pose, mimicking manipulation
micro-motions.
"""


def arm_pose_curriculum_phase4(
    env: "ManagerBasedRLEnv",
    env_ids: "Sequence[int]",
    command_term_name: str = "arm_pose_command",
    warmup_steps: int = 6000,
    hold_steps: int = 24000,
    pitch_amplitude: float = 1.5,
    roll_amplitude: float = 1.0,
    elbow_amplitude: float = 1.5,
    wobble_amplitude_levels: tuple = (0.0, 0.05, 0.10, 0.15),
    # p9 expansion ramps — level-indexed like wobble. None => gold-off (held at 0),
    # so the base task stays identical to p8_gold; a p9 job passes ramping tuples.
    yaw_amplitude_levels: "tuple | None" = None,
    decouple_lr_levels: "tuple | None" = None,
    pitch_overhead_amplitude_levels: "tuple | None" = None,
) -> "torch.Tensor":
    """Phase 4 + p9: wobble ramps stepwise; optionally ramp the p9 expansion DOF.

    Wobble levels (Phase 4):
        0 (warmup): wobble=0.00  — Phase 3 baseline (no wobble)
        1: wobble=0.05 rad  — small wobble (~3 deg amplitude)
        2: wobble=0.10 rad  — moderate wobble (~6 deg)
        3: wobble=0.15 rad  — significant wobble (~9 deg)

    p9 expansion: yaw_amplitude_levels / decouple_lr_levels /
    pitch_overhead_amplitude_levels are per-level tuples (level-indexed exactly
    like wobble). When None they stay at 0 -> the held envelope is identical to
    p8_gold. To grow the envelope for a gold warmstart WITHOUT an iter-0 shock,
    set level 0 of each to 0.0 (= gold) and ramp UP over later levels.

    Default hold_steps=24000 (~1000 iters per level).

    Returns the current envelope LEVEL INDEX (0..N-1) for logging, so
    Curriculum/arm_pose reports how far the yaw/decouple/overhead ramp has
    advanced (the wobble amplitude is pinned per level, so it was uninformative).
    """
    step = env.common_step_counter

    if step < warmup_steps:
        level_idx = 0
    else:
        levels_advanced = (step - warmup_steps) // hold_steps
        level_idx = min(int(levels_advanced), len(wobble_amplitude_levels) - 1)

    target_wobble = float(wobble_amplitude_levels[level_idx])

    def _pick(levels, default):
        # Index a per-level ramp tuple, clamped to its own length; None => default.
        if levels is None:
            return default
        return float(levels[min(level_idx, len(levels) - 1)])

    command_term = env.command_manager.get_term(command_term_name)
    command_term.cfg.pitch_amplitude = pitch_amplitude   # constant
    command_term.cfg.roll_amplitude = roll_amplitude     # constant
    command_term.cfg.elbow_amplitude = elbow_amplitude   # constant
    command_term.cfg.wobble_amplitude = target_wobble
    # p9 expansion: ramp yaw / decouple / overhead-pitch up the levels.
    # Defaults (None) keep these at 0 => identical to p8_gold.
    command_term.cfg.yaw_amplitude = _pick(yaw_amplitude_levels, 0.0)
    command_term.cfg.decouple_lr = _pick(decouple_lr_levels, 0.0)
    command_term.cfg.pitch_overhead_amplitude = _pick(pitch_overhead_amplitude_levels, 0.0)

    return torch.tensor(float(level_idx), device=env.device)

def sustained_push_curriculum(
    env: "ManagerBasedRLEnv",
    env_ids: "Sequence[int]",
    event_term_name: str = "sustained_push_apply",
    warmup_steps: int = 3000,
    hold_steps: int = 7200,
    hold_steps_per_level: tuple = None,
    levels: tuple = (
        ((0.0,  0.0),  (0.0, 0.0)),
        ((5.0,  15.0), (1.0, 2.0)),
        ((10.0, 25.0), (1.5, 3.0)),
        ((15.0, 50.0), (2.0, 4.0)),
    ),
) -> "torch.Tensor":
    """Stepwise curriculum for sustained external force magnitude and duration.
 
    Holds at levels[0] (no push) for `warmup_steps` to give the policy
    time to adapt to other new rewards (foot_stance_tracking) and the
    new push_robot impulse curriculum. Then advances one level every
    `hold_steps` (uniform) OR according to `hold_steps_per_level` tuple
    if provided.
 
    With `hold_steps_per_level`, each level can have its own dwell time.
    Useful for stretching high-force levels where the critic needs more
    time to converge to the new return distribution.
 
    All thresholds are in env.common_step_counter ticks.
    With num_steps_per_env=24, 1 PPO iteration = 24 ticks.
 
    Returns current max force magnitude (N) for logging.
    """
    step = env.common_step_counter
 
    if step < warmup_steps:
        force_range, duration_range = levels[0]
    elif hold_steps_per_level is not None:
        # Variable per-level dwell time — find level by cumulative ticks
        elapsed = step - warmup_steps
        cumulative = 0
        level_idx = len(levels) - 1   # default: max level reached
        for i, h in enumerate(hold_steps_per_level):
            cumulative += h
            if elapsed < cumulative:
                level_idx = i
                break
        level_idx = min(level_idx, len(levels) - 1)
        force_range, duration_range = levels[level_idx]
    else:
        # Uniform hold_steps (original behavior)
        levels_advanced = (step - warmup_steps) // hold_steps
        level_idx = min(int(levels_advanced), len(levels) - 1)
        force_range, duration_range = levels[level_idx]
 
    event_term = env.event_manager.get_term_cfg(event_term_name)
    event_term.params["force_magnitude_range"] = force_range
    event_term.params["duration_range_s"] = duration_range
 
    return torch.tensor(force_range[1], device=env.device)


def ik_workspace_scale_curriculum(
    env: "ManagerBasedRLEnv",
    env_ids: "Sequence[int]",
    command_term_name: str = "arm_pose_command",
    warmup_steps: int = 6000,
    hold_steps: int = 12000,
    scale_levels: tuple = (0.6, 0.8, 1.0),
) -> "torch.Tensor":
    """p11 IK envelope: grow the Cartesian target box of IKArmPoseCommand.

    workspace_scale multiplies the offset box the hand targets are drawn
    from. Early levels keep targets near the default hand pose (mostly
    reachable); the top level includes the stretch shell where the arm can
    only partially reach (the deployment partial-reach analog). Replaces the
    per-joint amplitude ramps of arm_pose_curriculum_phase4.

    Returns the current scale for logging (Curriculum/ik_workspace).
    """
    step = env.common_step_counter

    if step < warmup_steps:
        level_idx = 0
    else:
        levels_advanced = (step - warmup_steps) // hold_steps
        level_idx = min(int(levels_advanced), len(scale_levels) - 1)

    scale = float(scale_levels[level_idx])
    command_term = env.command_manager.get_term(command_term_name)
    command_term.cfg.workspace_scale = scale

    return torch.tensor(scale, device=env.device)


def desk_draw_reach_curriculum(
    env: "ManagerBasedRLEnv",
    env_ids: "Sequence[int]",
    command_term_name: str = "arm_pose_command",
    warmup_steps: int = 3000,
    hold_steps: int = 6000,
    far_levels: tuple = (0.15, 0.22, 0.30, 0.35),
) -> "torch.Tensor":
    """dp5_leancurric: grow the FAR edge of the desk-draw zone over training.

    A target 30 cm past the work zone from iteration 0 gives no gradient to
    climb — the lean has to be discovered in one jump. Ramping the far edge
    lets the body learn a small lean first and extend it. Only the forward
    (+x) edge moves; the near edge and the lateral range stay put.
    """
    step = env.common_step_counter
    idx = 0 if step < warmup_steps else min(int((step - warmup_steps) // hold_steps),
                                            len(far_levels) - 1)
    far = float(far_levels[idx])
    cmd = env.command_manager.get_term(command_term_name)
    lo = cmd.cfg.desk_x_range[0]
    cmd.cfg.desk_x_range = (lo, far)
    return torch.tensor(far, device=env.device)


def reward_schedule_curriculum(
    env: "ManagerBasedRLEnv",
    env_ids: "Sequence[int]",
    reward_term_name: str,
    weight_from: float | None = None,
    weight_to: float | None = None,
    params_from: dict | None = None,
    params_to: dict | None = None,
    ramp_steps: int = 48000,
    start_steps: int = 0,
) -> "torch.Tensor":
    """Ramp a reward term's WEIGHT and/or numeric PARAMS linearly from `*_from` to `*_to`.

    p14f_rampw (2026-09-22). The detonation anatomy (09-21) says a warmstart breaks on the ledger
    DELTA: the critic re-fits a stepped income, std rises on the new income. This enters the delta
    gradually instead -- the tilt delta (upright_bonus w 1 -> 3, std .025 -> .05) over ~2000 it.

    The ramp is RELATIVE TO THE FIRST CALL, not to common_step_counter=0: with --resume_curriculum
    the counter starts at the parent's step (~1.5e6), so an absolute schedule would already be
    finished. The first call latches t0 on the env (one latch per term name).

    `start_steps` delays the ramp start after t0 (default 0). Ticks are env.common_step_counter
    units (24 per PPO iteration at num_steps_per_env=24): ramp_steps 48000 = 2000 iterations.
    Returns the current weight (or the ramp fraction when only params are scheduled) for the
    Curriculum/<name> log.
    """
    latch = getattr(env, "_reward_schedule_t0", None)
    if latch is None:
        latch = {}
        env._reward_schedule_t0 = latch
    t0 = latch.setdefault(reward_term_name, int(env.common_step_counter))
    elapsed = int(env.common_step_counter) - t0 - int(start_steps)
    u = 0.0 if elapsed <= 0 else min(1.0, elapsed / float(max(1, ramp_steps)))
    term = env.reward_manager.get_term_cfg(reward_term_name)
    if weight_from is not None and weight_to is not None:
        term.weight = float(weight_from) + u * (float(weight_to) - float(weight_from))
    if params_from and params_to:
        for k, v1 in params_to.items():
            v0 = params_from.get(k, term.params.get(k))
            term.params[k] = float(v0) + u * (float(v1) - float(v0))
    out = term.weight if (weight_from is not None and weight_to is not None) else u
    return torch.tensor(float(out), device=env.device)


def reward_param_ramp(
    env: "ManagerBasedRLEnv",
    env_ids: "Sequence[int]",
    reward_term_name: str,
    param: str,
    value_from: float,
    value_to: float,
    start_step: int,
    ramp_steps: int,
) -> "torch.Tensor":
    """Ramp ONE numeric param of a reward term linearly from value_from to value_to between two ABSOLUTE env.common_step_counter
    ticks: value_from while step <= start_step, value_to from start_step + ramp_steps on (lm7j 2026-11-03: feet_swing.target_height
    0.04 -> 0.08 m).

    Absolute ticks like push_velocity_curriculum, NOT a first-call latch (reward_schedule_curriculum latches t0 at construction, before
    train.py applies the --resume_curriculum offset -- Bible rule 29's bug): with --resume_curriculum the counter starts at the
    parent's iteration x 24, so a row anchors the ramp at (parent_it + N) x 24 the way lm7f's hold_until_step does, and the ramp
    survives a resume of the row itself (the counter is the row's own iteration x 24 again). Ticks = 24 per PPO iteration at
    num_steps_per_env 24: ramp_steps 48000 = 2000 iterations. Returns the current value for the Curriculum/<name> log.
    Proof of life: one line at the first call (the wrapper's reset, tick 0), one per 2400 ticks (100 it) until the ramp ends -- so the
    --resume_curriculum jump re-prints it at the parent's tick -- and one at the end."""
    step = int(env.common_step_counter)
    u = 0.0 if step <= int(start_step) else min(1.0, (step - int(start_step)) / float(max(1, int(ramp_steps))))
    v = float(value_from) + u * (float(value_to) - float(value_from))
    env.reward_manager.get_term_cfg(reward_term_name).params[param] = v
    key = f"_reward_param_ramp_{reward_term_name}_{param}"
    st = getattr(env, key, None)
    if st is None or (not st["done"] and (step - st["step"] >= 2400 or u >= 1.0)):   # every 100 it until the end; the resume jump (0 -> parent x 24) re-prints
        print(f"[curriculum] {reward_term_name}.{param} = {v:.4f} (u {u:.3f}; tick {step}, ramp {int(start_step)} -> {int(start_step) + int(ramp_steps)} "
              f"= it {int(start_step) // 24} -> {(int(start_step) + int(ramp_steps)) // 24})", flush=True)
        setattr(env, key, {"step": step, "done": u >= 1.0})
    return torch.tensor(v, device=env.device)
