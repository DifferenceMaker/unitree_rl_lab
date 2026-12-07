"""stick gene (2026-12-07): joint friction that STICKS at rest -- PhysX's native joint friction (static / dynamic effort, Nm) per env per
joint, drawn around the gantry measurement. A NEW cfg variant: nothing calls it unless a job does, so every existing task (the s8 task
and its parent included) resolves to exactly the cfg it had (proof: scripts/stick/dump_env_cfg.py, empty env.yaml diff before / after).
The law: mdp/stick.py; the numbers: stick_ranges.py; the acceptance check: scripts/stick/gantry_replay.py + compare_gantry.py.

    gene_stick_friction(cfg)                                    the band x0.7-1.3 around each joint's own measured value, startup draw
    gene_stick_friction(cfg, scale=0.5, band=(0.8, 1.2), centre="pair_mean", event_mode="reset")
    gene_stick_friction(cfg, mode="fixed", values={"left_ankle_pitch_joint": 1.19})        exact values (the rest 0)
    study_s8_stick(cfg, stick_scale=1.0, **study_s8 keywords)   the s8 gene, then this one (s8's own friction lever dr_fric must stay 0)

Job line (the queue's edit_raw):
    __import__("unitree_rl_lab.tasks.locomotion.robots.h1_2.stick_env_cfg", fromlist=["x"]).gene_stick_friction(self)

event_mode "startup" (default): one draw per env for the whole run, written once (PhysX joint properties are CPU writes; Isaac Lab's
advice, and s8's convention for its PhysX-side groups). "reset": redrawn for the resetting envs at every reset (each call moves the
whole (num_envs, num_joints, 3) friction tensor through the CPU).
"""
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg

from unitree_rl_lab.tasks.locomotion.mdp import stick as ST

from . import stick_ranges as RS

EVENT = "stick_friction"
LEG_TORSO_GROUPS = ("hip_yaw", "hip_pitch_roll", "knee", "ankle_pitch", "ankle_roll", "torso")   # UNITREE_H1_2's 13 leg + torso joints


def _check_plant(cfg):
    """the plant underneath: explicit actuators on every leg / torso joint, no friction configured anywhere, no s8 Coulomb on"""
    robot = cfg.scene.robot
    assert set(LEG_TORSO_GROUPS) <= set(robot.actuators), f"[stick] actuator groups {LEG_TORSO_GROUPS} in {sorted(robot.actuators)}"
    for name, a in robot.actuators.items():
        if name in LEG_TORSO_GROUPS:
            assert not getattr(a.class_type, "is_implicit_model", False), f"[stick] {name}: an explicit actuator underneath"
        for k in ("friction", "dynamic_friction", "viscous_friction"):
            v = getattr(a, k, None)
            assert v in (None, 0.0) or (isinstance(v, dict) and not any(v.values())), \
                f"[stick] actuator {name}.{k} = {v} underneath (the lineage trained with joint friction 0)"
        assert not getattr(a, "coulomb", False), f"[stick] actuator {name} has s8's Coulomb law on (dr_fric > 0): one friction law only"
    assert getattr(cfg.events, EVENT, None) is None, f"[stick] events.{EVENT} already exists"


def gene_stick_friction(cfg, mode: str = "band", scale: float = 1.0, band: tuple = RS.BAND, centre: str = "side",
                        values: dict | None = None, static_ratio: float = 1.0, event_mode: str = "startup"):
    """add events.stick_friction (mdp/stick.py) with the ranges of stick_ranges.ranges(...) (module doc)"""
    assert event_mode in ("startup", "reset"), f"[stick] event_mode startup / reset, got {event_mode!r}"
    _check_plant(cfg)
    table = RS.ranges(mode, scale, band, centre, values)
    setattr(cfg.events, EVENT, EventTerm(func=ST.stick_friction, mode=event_mode,
                                         params={"fs_range_per_joint": {j: [lo, hi] for j, (lo, hi) in table.items()},
                                                 "static_ratio": float(static_ratio), "asset_cfg": SceneEntityCfg("robot")}))
    what = f"fixed {values}" if mode == "fixed" else f"band x{band[0]:g}-{band[1]:g} about the {centre} value, scale {float(scale):g}"
    print(f"[stick] joint friction (PhysX static {float(static_ratio):g} x Fs / dynamic Fs, Nm) per env per joint at {event_mode}, {what}: "
          + RS.describe(table), flush=True)


def study_s8_stick(cfg, stick_scale: float = 1.0, stick_band: tuple = RS.BAND, stick_centre: str = "side",
                   stick_static_ratio: float = 1.0, stick_event_mode: str = "startup", **s8_kwargs):
    """study_s8(cfg, **s8_kwargs) (the s8 gene, unchanged) + gene_stick_friction at the given band. stick_scale 0 = s8 alone."""
    from .s8_env_cfg import study_s8
    assert float(s8_kwargs.get("dr_fric", 0.0)) == 0.0, "[stick] s8's dr_fric is a second friction law: keep it 0 with the stick gene"
    study_s8(cfg, **s8_kwargs)
    if float(stick_scale) > 0.0:
        gene_stick_friction(cfg, "band", stick_scale, stick_band, stick_centre, None, stick_static_ratio, stick_event_mode)
