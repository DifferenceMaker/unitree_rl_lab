"""route (b), EVALUATED and NOT chosen (2026-12-07): an actuator-level stick-slip law, for the gantry replay's comparison only (not
part of the training package). An elasto-plastic ("bristle") Coulomb friction on top of the s8 plant actuator:

    d = q - z                                  z = the anchor (per env per joint), set to q at a reset
    if |k_s d| > Fs:  z <- q - sign(d) Fs / k_s       the anchor slides: friction = Fs while slipping
    tau_f = clip(k_s d + c_s qd, -Fs, Fs)      the sim gets motor - tau_f (applied_effort stays the motor's torque, as in s8)

It HOLDS a static load up to Fs with a pre-slide deflection Fs / k_s, whatever the joint's inertia. The catch is the explicit step: the
bristle is a spring the actuator holds over a physics step, so k_s and c_s are bounded by the SMALLEST joint inertia the joint can show,
its armature a (M_jj >= a): with symplectic Euler, h C / M < 2 and h^2 K / M < 4 - 2 h C / M. Chosen: k_s = 0.5 a / dt^2, c_s = 0.5 a /
dt, e.g. the ankle (a 0.0102): k_s = 204 Nm/rad (pre-slide 1.19 / 204 = 5.8 mrad), c_s = 1.02 Nm s/rad; worst case M = a: h C / M =
(2 + 1.02) 0.005 / 0.0102 = 1.48 < 2, h^2 K / M = 0.60 < 4 - 2.96 = 1.04. A hip (a 0.160, hanging leg M ~ 1.5): k_s = 3210 Nm/rad,
and the stuck joint becomes a 7.6 Hz mode damped by kd + c_s = 2.5 + 16 = 18.5 -> zeta 0.13: an artefact of the finite bristle that
the real (rigidly stuck) joint does not have.
"""
from __future__ import annotations

import torch
from isaaclab.utils import configclass

from unitree_rl_lab.tasks.locomotion.mdp.s8 import S8PlantActuator, S8PlantActuatorCfg


class BristlePDActuator(S8PlantActuator):
    cfg: "BristlePDActuatorCfg"

    def __init__(self, cfg: "BristlePDActuatorCfg", *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        n, J, dev = self._num_envs, self.num_joints, self._device
        a = self.armature.to(dev).float()
        dt = float(cfg.physics_dt)
        self.stick_fs = torch.zeros(n, J, device=dev)          # Nm, per env per joint (0 = off)
        self.stick_k = float(cfg.k_gamma) * a / dt ** 2          # Nm/rad
        self.stick_c = float(cfg.c_beta) * a / dt                # Nm s/rad
        self.stick_z = torch.zeros(n, J, device=dev)
        self._stick_fresh = torch.ones(n, dtype=torch.bool, device=dev)
        self.stick_effort = torch.zeros(n, J, device=dev)

    def reset(self, env_ids):
        super().reset(env_ids)
        if env_ids is None or isinstance(env_ids, slice):
            self._stick_fresh[:] = True
        else:
            self._stick_fresh[torch.as_tensor(env_ids, device=self._device, dtype=torch.long)] = True

    def compute(self, control_action, joint_pos: torch.Tensor, joint_vel: torch.Tensor):
        control_action = super().compute(control_action, joint_pos, joint_vel)      # PD (+ s8 delay / tanh friction when on)
        self.stick_z = torch.where(self._stick_fresh.unsqueeze(1), joint_pos, self.stick_z)
        self._stick_fresh[:] = False
        d = joint_pos - self.stick_z
        lim = self.stick_fs / self.stick_k.clamp(min=1e-9)
        slip = d.abs() > lim
        self.stick_z = torch.where(slip, joint_pos - torch.sign(d) * lim, self.stick_z)
        d = joint_pos - self.stick_z
        f = self.stick_k * d + self.stick_c * joint_vel
        self.stick_effort = torch.maximum(torch.minimum(f, self.stick_fs), -self.stick_fs)
        control_action.joint_efforts = control_action.joint_efforts - self.stick_effort
        return control_action


@configclass
class BristlePDActuatorCfg(S8PlantActuatorCfg):
    class_type: type = BristlePDActuator
    k_gamma: float = 0.5
    c_beta: float = 0.5
