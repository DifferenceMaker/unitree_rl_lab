import numpy as np
import os
import yaml

from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils import class_to_dict
from isaaclab.utils.string import resolve_matching_names


def format_value(x):
    if isinstance(x, float):
        return float(f"{x:.3g}")
    elif isinstance(x, (list, tuple)):
        # TUPLES MUST BECOME LISTS. deploy.yaml is a cross-language contract read by
        # MovementModule and BridgeModule with SafeLoaders; a Python tuple survives
        # yaml.dump as !!python/tuple and makes the file unparseable there. Bridge then
        # silently falls back to config.py PD gains (arms kp 30 instead of the trained
        # 40). Hit every dp8/dp8b run, whose jobs set anchor_point hold_range_s and
        # dropout_range_s as tuples.
        return [format_value(i) for i in x]
    elif isinstance(x, dict):
        return {k: format_value(v) for k, v in x.items()}
    else:
        return x


def _plain(x):
    """tuples -> lists and numpy / torch scalars -> float or bool, at FULL precision (format_value keeps 3 significant digits)"""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x)
    if hasattr(x, "item"):                       # a 0-d torch tensor
        return _plain(x.item())
    return x


def _goal_pose_block(env: ManagerBasedRLEnv):
    """The goal-pose walk (line gp, 2026-12-23): what the deploy side needs to build the observation terms goal_slots / goal_fine
    and to judge the observed "stop stepping" box, read from the env's GoalPoseCommand, so the robot stack holds no number of its
    own (mdp/gp_core.py has the formulas):
        error   e = (ex, ey, eyaw): the world goal seen from the torso_link point `point` (its ground projection), in the torso_link
                heading frame (x ahead, y left), eyaw = wrap(goal yaw - torso_link yaw); m, m, rad. No goal -> e = 0.
        slots   s = min(max(k e, lo), hi)                  (goal_slots, the parent walk's three command columns)
        fine    f = min(max(e / scale, -1), 1), 0 when off  (goal_fine)
        box     inside = (|e_xy| < enter_xy and |eyaw| < enter_yaw) or (inside before and |e_xy| < leave_xy and |eyaw| < leave_yaw)
                (m, rad); the reward's gate in training, the hand-over decision on the robot; never an observation
    plus the error model and the goal distribution the policy was trained on (the exam's localiser model, the commander's
    hand-over envelope). None for every other command: no key is written, so an older policy's deploy.yaml stays byte-identical."""
    cm = getattr(env, "command_manager", None)
    if cm is None or "base_velocity" not in cm.active_terms:
        return None
    term = cm.get_term("base_velocity")
    if type(term).__name__ != "GoalPoseCommand":
        return None
    from unitree_rl_lab.tasks.locomotion.mdp import gp_core as GC

    c = term.cfg
    names = list(env.observation_manager.active_terms["policy"])
    for k in ("goal_slots", "goal_fine"):
        assert k in names, f"[export_deploy_cfg] a GoalPoseCommand policy without the observation term {k}: {names}"
    enter_xy, enter_yaw, leave_xy, leave_yaw = term.box
    lead = dict(c.lead)
    lead["p"] = c.p_lead
    return _plain({
        "error": {"body": "torso_link", "point": GC.TORSO_POINT,
                  "heading": "torso_link yaw = pelvis yaw + torso_joint",
                  "frame": "the goal seen from the point, x ahead / y left in the torso heading frame; yaw = wrap(goal - torso)",
                  "units": ["m", "m", "rad"], "no_goal": "zeros"},
        "slots": {"term": "goal_slots", "k": [c.k_xy, c.k_xy, c.k_yaw], "lo": c.box_lo, "hi": c.box_hi},
        "fine": {"term": "goal_fine", "scale": c.fine, "on": bool(c.fine_on)},
        "box": {"enter_xy": enter_xy, "enter_yaw": enter_yaw, "leave_xy": leave_xy, "leave_yaw": leave_yaw},
        "trained_error_model": dict(c.obs),
        "trained_goals": {"goal": dict(c.goal), "lead": lead, "t0_s": c.t0, "v_nom": c.v_nom, "w_nom": c.w_nom},
    })


def _carry2_block(env: ManagerBasedRLEnv, cfg: dict):
    """The carry2 walk (line carry, 2026-12-23): the hold-pose contract, written ONLY when the policy reads the carry2 hold inputs
    (observation terms carry2_hold_x / _out / _z), so every other deploy.yaml stays byte-identical. In training each episode's hold
    pose q_h (14 arm angles, left then right, carry2_core.ARM_JOINTS order) IS that env's default arm pose and action offset, so
    action 0 means "hold q_h". default_joint_pos / actions.*.offset above are env 0's = the walk's nominal arms (carry2_hold_pose
    keeps env 0 on the nominal entry). At the balance -> carry switch the deploy side replaces the 14 arm entries of both with q_h
    (the balance stack's last COMMANDED arm targets, decision 2026-12-23) and feeds the hold inputs computed from q_h:
        grip g = the palm centre grip_offset_m past the wrist yaw joint along the wrist_yaw_link x axis, torso_link frame (FK of the
                 URDF below, from q_h, not from the encoders), per hand; out = y for the left hand, -y for the right
        inputs  carry2_hold_x / _out / _z = (left, right) pairs of (value - centre) x scale (no clip), zeros when enabled is false
    mdp/carry2_core.py has the formulas (arm_fk, grip_point, hold_features); the switch rules are the stack plan of 2026-12-23."""
    obs_names = list(env.observation_manager.active_terms["policy"])
    terms = [n for n in obs_names if n.startswith("carry2_hold_")]
    if not terms:
        return None
    from unitree_rl_lab.tasks.locomotion.mdp import carry2 as C2M
    from unitree_rl_lab.tasks.locomotion.mdp import carry2_core as C2

    asset: Articulation = env.scene["robot"]
    names = list(asset.data.joint_names)
    arm_names = [f"{s}_{j}_joint" for s in C2.SIDES for j in C2.ARM_JOINTS]
    sdk = set(n for n in env.cfg.scene.robot.joint_sdk_names if n)
    deployable = [n for n in names if n in sdk]
    idx_default = [deployable.index(n) for n in arm_names]          # positions in deploy.yaml default_joint_pos (articulation order)
    q_nom = np.array(C2.NOMINAL_Q, dtype=np.float64)
    nominal = np.concatenate([q_nom, q_nom * np.array(C2.MIRROR_SIGN, dtype=np.float64)]) + 0.0   # left, then right (mirror_q); + 0.0: no -0.0
    env0 = np.array([cfg["default_joint_pos"][i] for i in idx_default], dtype=np.float64)
    assert np.abs(env0 - nominal).max() < 1e-3, f"[export_deploy_cfg] carry2: env 0's arm default {env0} is not the nominal hold {nominal}"
    offsets = {}
    for a_name, term in zip(env.action_manager.active_terms, env.action_manager._terms.values()):
        jid = term._joint_ids
        cols = list(range(len(names))) if jid == slice(None) else [int(j) for j in jid]
        offsets[a_name] = [cols.index(names.index(n)) for n in arm_names]   # positions in actions.<term>.offset
    ev = env.event_manager.get_term_cfg(C2M.EVENT_POSE)
    return _plain({
        "arm_joints": arm_names,
        "arm_index_default_joint_pos": idx_default,
        "arm_index_action_offset": offsets,
        "nominal_q_hold": nominal.tolist(),
        "q_hold_source": "commanded",
        "switch": {"arm_park": False, "shadow_q_hold": "rolling", "freeze_at_switch": True, "arm_speed_max_rad_s": 0.05, "still_frames": 5},
        "hold_inputs": {"terms": terms, "enabled": bool(ev.params.get("feat_on", True)), "frame": "torso_link",
                        "grip_offset_m": C2.R_GRIP, "grip_axis": "wrist_yaw_link x", "pair_order": list(C2.SIDES),
                        "out_sign": [1.0, -1.0], "centre": list(C2.FEAT_CENTRE), "scale": C2.FEAT_SCALE},
        "validate": "carry2_core.check_arm on both arms (joint limits, adduction, region, clearance, statics >= M_MIN at R_RANGE[1])",
        "urdf": C2.URDF_NAME, "urdf_md5": C2.URDF_MD5,
    })


class _TolerantLoader(yaml.SafeLoader):
    """a dumped agent.yaml / env.yaml may carry !!python/... tags; they are not needed here"""


_TolerantLoader.add_multi_constructor("tag:yaml.org,2002:python/", lambda ldr, suffix, node: None)


def _raw_action_clip(log_dir):
    """The run's raw-action clip (2026-12-23): `clip_actions` of <log_dir>/params/agent.yaml, the file train.py dumps just before
    this exporter runs. train.py --clip_actions c makes the rsl_rl wrapper (RslRlVecEnvWrapper.step) clamp the RAW policy output
    to [-c, c] before env.step, so the action manager, the last_action observation and the action term all see the clamped
    action. The deploy side must do the same: deploy.yaml gets the top-level key raw_action_clip (MovementModule policy_contract
    clip_raw_action). None (no agent.yaml, clip_actions null) = no key, so every other policy's deploy.yaml stays byte-identical."""
    path = os.path.join(log_dir, "params", "agent.yaml")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        agent = yaml.load(f, Loader=_TolerantLoader) or {}
    c = agent.get("clip_actions")
    if c is None:
        return None
    c = float(c)
    assert c > 0.0, f"[export_deploy_cfg] agent.yaml clip_actions {c} must be > 0"
    return c


def export_deploy_cfg(env: ManagerBasedRLEnv, log_dir):
    asset: Articulation = env.scene["robot"]
    joint_sdk_names = env.cfg.scene.robot.joint_sdk_names

    # Filter asset joints to those declared in joint_sdk_names. Joints absent from
    # the SDK ordering (e.g. Inspire hand joints on a separate USB-serial bus) are
    # not deployed via DDS motor commands and must be excluded from the deploy map.
    sdk_joint_set = set(n for n in joint_sdk_names if n)
    deployable_indices = [i for i, n in enumerate(asset.data.joint_names) if n in sdk_joint_set]
    deployable_joints = [asset.data.joint_names[i] for i in deployable_indices]

    joint_ids_map, _ = resolve_matching_names(deployable_joints, joint_sdk_names, preserve_order=True)

    cfg = {}  # noqa: SIM904
    cfg["joint_ids_map"] = joint_ids_map
    cfg["step_dt"] = env.cfg.sim.dt * env.cfg.decimation

    stiffness_full = asset.data.default_joint_stiffness[0].detach().cpu().numpy()
    damping_full = asset.data.default_joint_damping[0].detach().cpu().numpy()
    pos_full = asset.data.default_joint_pos[0].detach().cpu().numpy()

    stiffness = np.zeros(len(joint_sdk_names))
    stiffness[joint_ids_map] = stiffness_full[deployable_indices].tolist()
    cfg["stiffness"] = stiffness.tolist()

    damping = np.zeros(len(joint_sdk_names))
    damping[joint_ids_map] = damping_full[deployable_indices].tolist()
    cfg["damping"] = damping.tolist()

    cfg["default_joint_pos"] = pos_full[deployable_indices].tolist()

    # --- commands ---
    cfg["commands"] = {}
    if hasattr(env.cfg.commands, "base_velocity"):  # some environments do not have base_velocity command
        cfg["commands"]["base_velocity"] = {}
        if hasattr(env.cfg.commands.base_velocity, "limit_ranges"):
            ranges = env.cfg.commands.base_velocity.limit_ranges.to_dict()
        else:
            ranges = env.cfg.commands.base_velocity.ranges.to_dict()
        for item_name in ["lin_vel_x", "lin_vel_y", "ang_vel_z"]:
            ranges[item_name] = list(ranges[item_name])
        cfg["commands"]["base_velocity"]["ranges"] = ranges

    # --- actions ---
    action_names = env.action_manager.active_terms
    action_terms = zip(action_names, env.action_manager._terms.values())
    cfg["actions"] = {}
    for action_name, action_term in action_terms:
        term_cfg = action_term.cfg.copy()
        if isinstance(term_cfg.scale, float):
            term_cfg.scale = [term_cfg.scale for _ in range(action_term.action_dim)]
        else:  # dict
            term_cfg.scale = action_term._scale[0].detach().cpu().numpy().tolist()
        if term_cfg.clip is not None:
            term_cfg.clip = action_term._clip[0].detach().cpu().numpy().tolist()
        if action_name in ["JointPositionAction", "JointVelocityAction"]:
            # RelativeJointPositionActionCfg has use_zero_offset instead of
            # use_default_offset — its offset is always zero.
            if getattr(term_cfg, "use_default_offset", False):
                term_cfg.offset = action_term._offset[0].detach().cpu().numpy().tolist()
            else:
                term_cfg.offset = [0.0 for _ in range(action_term.action_dim)]
        # clean cfg
        term_cfg = term_cfg.to_dict()
        for _ in ["class_type", "asset_name", "debug_vis", "preserve_order", "use_default_offset", "use_zero_offset"]:
            term_cfg.pop(_, None)
        cfg["actions"][action_name] = term_cfg
        # Deploy runner must know the target transform: absolute
        # (default_offset + scale*a) vs relative (measured_q + scale*a,
        # LieDown line / HoST β bound).
        cfg["actions"][action_name]["relative"] = "Relative" in type(action_term).__name__
        if action_term._joint_ids == slice(None):
            cfg["actions"][action_name]["joint_ids"] = None
        else:
            cfg["actions"][action_name]["joint_ids"] = action_term._joint_ids

    # --- observations ---
    obs_names = env.observation_manager.active_terms["policy"]
    obs_cfgs = env.observation_manager._group_obs_term_cfgs["policy"]
    obs_terms = zip(obs_names, obs_cfgs)
    cfg["observations"] = {}
    frame_dims, hist = [], []
    for obs_name, obs_cfg in obs_terms:
        obs_dims = tuple(obs_cfg.func(env, **obs_cfg.params).shape)
        frame_dims.append(int(np.prod(obs_dims[1:])))
        hist.append(max(1, int(obs_cfg.history_length or 0)))
        assert hist[-1] == 1 or obs_cfg.flatten_history_dim, f"policy/{obs_name}: an unflattened history cannot be deployed"
        term_cfg = obs_cfg.copy()
        if term_cfg.scale is not None:
            scale = term_cfg.scale.detach().cpu().numpy().tolist()
            if isinstance(scale, float):
                term_cfg.scale = [scale for _ in range(obs_dims[1])]
            else:
                term_cfg.scale = scale
        else:
            term_cfg.scale = [1.0 for _ in range(obs_dims[1])]
        if term_cfg.clip is not None:
            term_cfg.clip = list(term_cfg.clip)
        if term_cfg.history_length == 0:
            term_cfg.history_length = 1
        # clean cfg
        term_cfg = term_cfg.to_dict()
        for _ in ["func", "modifiers", "noise", "flatten_history_dim"]:
            del term_cfg[_]
        cfg["observations"][obs_name] = term_cfg

    # --- observation history (2026-12-07): written ONLY when a policy term has history_length > 1, so a history-free
    # deploy.yaml stays byte-identical. Per-term lengths are already in observations.<term>.history_length; this block states
    # the layout and the reset rule the deploy side must reproduce (Isaac Lab ObservationManager.compute_group +
    # CircularBuffer: term-major blocks, oldest frame first; the first frame after a reset fills every slot).
    if max(hist, default=1) > 1:
        cfg["obs_history"] = {
            "history_length": hist[0] if len(set(hist)) == 1 else None,   # None = per term, see observations.<term>
            "layout": "term_major_oldest_first",
            "reset": "first_frame_fills",
            "frame_dim": int(sum(frame_dims)),
            "obs_dim": int(sum(d * h for d, h in zip(frame_dims, hist))),
        }

    # --- save config file ---
    filename = os.path.join(log_dir, "params", "deploy.yaml")
    if not os.path.exists(os.path.dirname(filename)):
        os.makedirs(os.path.dirname(filename), exist_ok=True)
    if not isinstance(cfg, dict):
        cfg = class_to_dict(cfg)
    cfg = format_value(cfg)
    # the goal-pose walk's block (2026-12-23), added AFTER format_value: its numbers keep full precision (3 significant digits would
    # turn the torso point 0.42333 into 0.423 and the fine heading scale 5 deg = 0.0872665 rad into 0.0873)
    goal = _goal_pose_block(env)
    if goal is not None:
        cfg["commands"]["goal_pose"] = goal
    # the carry2 hold-pose contract (2026-12-23), also at full precision; None (no key) for every policy without the hold inputs
    carry2 = _carry2_block(env, cfg)
    if carry2 is not None:
        cfg["carry2"] = carry2
    # the raw-action clip (2026-12-23): the LAST top-level key, at full precision, only for a run trained with --clip_actions.
    # A different thing from actions.<term>.clip (per-joint bounds on the PROCESSED target a * scale + offset).
    rclip = _raw_action_clip(log_dir)
    if rclip is not None:
        cfg["raw_action_clip"] = rclip
    with open(filename, "w") as f:
        yaml.dump(cfg, f, default_flow_style=None, sort_keys=False)
