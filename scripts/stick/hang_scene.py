"""the HANGING robot in Isaac (2026-12-07): the s8 parent's robot -- same URDF, actuator groups, gains, armature, limits, sim dt and
PhysX solver settings, read from the RESOLVED task cfg (Unitree-H1_2-LM7U + study_s8 at its defaults = s7_t27_a's env.yaml) -- with the
root link (pelvis) fixed in the air, feet free, nothing else in the scene. Import AFTER the AppLauncher has started.

    robot_cfg, sim_cfg = parent_robot_cfg()             # the parent's cfgs (copies)
    sim, scene, robot = build(robot_cfg, sim_cfg, num_envs)
"""
from __future__ import annotations

import json
import os
import tempfile

S8_GENE = '__import__("unitree_rl_lab.tasks.locomotion.robots.h1_2.s8_env_cfg", fromlist=["x"]).study_s8(self)'
TASK = "Unitree-H1_2-LM7U"
HANG_Z = 2.0                                     # m: pelvis height; the soles hang ~1 m above z = 0 (there is no ground)

# SDK motor order 0..26 (joint_excite / the 27-joint lowstate), Isaac names
SDK27 = ("left_hip_yaw_joint", "left_hip_pitch_joint", "left_hip_roll_joint", "left_knee_joint", "left_ankle_pitch_joint",
         "left_ankle_roll_joint", "right_hip_yaw_joint", "right_hip_pitch_joint", "right_hip_roll_joint", "right_knee_joint",
         "right_ankle_pitch_joint", "right_ankle_roll_joint", "torso_joint",
         "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_pitch_joint",
         "left_elbow_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
         "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_pitch_joint",
         "right_elbow_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint")


def parent_env_cfg():
    """the s8 parent's env cfg exactly as a queue job builds it (QUEUE_JOB_JSON with study_s8(self) at its defaults)"""
    fd, path = tempfile.mkstemp(suffix=".json", prefix="hang_scene_")
    with os.fdopen(fd, "w") as f:
        json.dump({"job": "hang_scene", "edit_raw": [S8_GENE]}, f)
    old = os.environ.get("QUEUE_JOB_JSON")
    os.environ["QUEUE_JOB_JSON"] = path
    try:
        import isaaclab_tasks  # noqa: F401
        from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

        import unitree_rl_lab.tasks  # noqa: F401
        cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    finally:
        if old is None:
            os.environ.pop("QUEUE_JOB_JSON", None)
        else:
            os.environ["QUEUE_JOB_JSON"] = old
        os.unlink(path)
    return cfg


def parent_robot_cfg(usd_dir: str | None = None):
    """-> (robot ArticulationCfg, SimulationCfg, the env cfg) of the parent, the robot moved to the hanging set-up. usd_dir: where the
    URDF converter caches its USD (None = Isaac Lab's /tmp/IsaacLab default)"""
    cfg = parent_env_cfg()
    assert os.path.isfile(cfg.scene.robot.spawn.asset_path), (f"[hang_scene] {cfg.scene.robot.spawn.asset_path} missing: set ROBOT_ASSETS_DIR "
                                                              "to aspired-isaac-lab/assets (the training hosts' layout)")
    rc = cfg.scene.robot.replace(prim_path="/World/envs/env_.*/Robot")
    if usd_dir:
        rc.spawn.usd_dir = usd_dir
    rc.spawn.articulation_props.fix_root_link = True
    rc.init_state.pos = (0.0, 0.0, HANG_Z)
    return rc, cfg.sim, cfg


def build(robot_cfg, sim_cfg, num_envs: int, spacing: float = 2.5, device: str = "cuda:0"):
    """-> (SimulationContext, InteractiveScene, Articulation) after sim.reset()"""
    import isaaclab.sim as sim_utils
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.utils import configclass

    sim_cfg = sim_cfg.replace(device=device)
    sim = sim_utils.SimulationContext(sim_cfg)

    @configclass
    class HangSceneCfg(InteractiveSceneCfg):
        robot = robot_cfg

    scene = InteractiveScene(HangSceneCfg(num_envs=num_envs, env_spacing=spacing, replicate_physics=True))
    sim.reset()
    return sim, scene, scene["robot"]


def sdk_to_isaac(robot):
    """-> list: Isaac joint index of each of the 27 SDK motors"""
    out = []
    for n in SDK27:
        ids, _ = robot.find_joints(f"^{n}$")
        assert len(ids) == 1, f"[hang_scene] joint {n}: {ids}"
        out.append(int(ids[0]))
    return out
