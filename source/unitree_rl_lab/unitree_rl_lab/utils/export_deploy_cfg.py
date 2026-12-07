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
    with open(filename, "w") as f:
        yaml.dump(cfg, f, default_flow_style=None, sort_keys=False)
