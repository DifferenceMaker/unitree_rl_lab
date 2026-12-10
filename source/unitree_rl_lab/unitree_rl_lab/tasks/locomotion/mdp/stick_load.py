"""stick load (2026-12-10): LOAD-DEPENDENT joint friction on top of the stick friction (mdp/stick.py), from the gantry's raised-leg runs
(robots/h1_2/stick_load_ranges.py). Default OFF: only the gene robots/h1_2/stick_env_cfg.gene_stick_load adds the event below; no
existing task, row or lever changes.

THE LAW, per joint of the table (the four hip pitch / roll joints), at EVERY PHYSICS STEP:

    Fs = Fs0 + mu |tau_m|        PhysX joint friction: static = static_ratio x Fs, dynamic = Fs, viscous unchanged

  Fs0    the joint's LIVE base friction in that env: what the stick event (stick_friction) or the ADR's stick group wrote last, read at
         every write from the articulation's buffers asset.data.joint_dynamic_friction_coeff / joint_friction_coeff (both writers keep
         them equal to PhysX: Isaac Lab's write_joint_friction_coefficient_to_sim, mdp/adr.py write_group). The written static is
         static0 + static_ratio mu |tau_m| with static0 = static_ratio Fs0 there, so mu = 0 writes Fs0 and static0 back BIT FOR BIT.
         The buffers stay the base: the load term writes PhysX only.
  mu     per env per joint, drawn at every reset of the env, U(lo_j, hi_j) (CPU draw, like the stick event: the GPU stream is not shifted)
  tau_m  the joint's motor torque of the PREVIOUS physics step = asset.data.applied_torque, the actuator's applied effort AFTER its
         effort clip (Isaac Lab actuators/actuator_pd.py:195, copied into the data at assets/articulation/articulation.py:1901). 0 at the
         first physics step after a reset (the buffer still holds the old episode's torque), NaN read as 0.

It stays PhysX's implicit friction (mdp/stick.py's doc): the solver applies the torque that stops the joint up to the static level, so the
joint HOLDS at rest; the load only moves that level. Not a tanh(velocity) torque.

WHY tau_m. It is what the simulator knows at every step (the true load on a joint -- gravity, coupling, contact -- is not available per
joint), and it is what the robot's torque estimate reads on the gantry. It contains the friction it overcomes: moving against the load
Fs is mu Fs higher, moving with it mu Fs lower than a law on the true load would give (of order mu tau_c ~ 0.076 x 2 Nm = 0.15 Nm). That
does NOT bias the measured numbers: the gantry analysis reads the same line. On the slow triangle under a gravity load L with |L| > Fs
the motor torque is |L| + Fs_up going one way and |L| - Fs_dn going back, and the law gives

    Fs_up = tau_0 + mu (|L| + Fs_up)  ->  Fs_up = (tau_0 + mu |L|) / (1 - mu),      Fs_dn = (tau_0 + mu |L|) / (1 + mu)

joint_excite reads tau_c = (Fs_up + Fs_dn) / 2 = (tau_0 + mu |L|) / (1 - mu^2) and load = |L| + (Fs_up - Fs_dn) / 2 = |L| + mu tau_c,
so tau_0 + mu load = tau_0 + mu |L| + mu^2 tau_c = tau_c (1 - mu^2) + mu^2 tau_c = tau_c: the fitted line itself, and the measured
(tau_0, mu) plug in unchanged. Worked (L hip pitch, tau_0 1.86, mu 0.076, |L| 29 Nm): tau_c = (1.86 + 2.204) / (1 - 0.00578) = 4.088 Nm,
load = 29 + 0.076 x 4.088 = 29.31 Nm, 1.86 + 0.076 x 29.31 = 4.088. Below |L| = Fs the torque changes sign one way and the identity no
longer holds (the measured loads are 3.5 .. 29 Nm). scripts/test_stick_load.py checks it in a 1-DoF integrator with stick.implicit_coulomb.

THE HOOK (installed Isaac Lab 0.54.3, read 2026-12-10). ManagerBasedRLEnv.step (envs/manager_based_rl_env.py:182-197) runs, per physics
step: action_manager.apply_action, scene.write_data_to_sim, sim.step, scene.update. scene.write_data_to_sim (scene/interactive_scene.py:
468-469) calls Articulation.write_data_to_sim (assets/articulation/articulation.py:218), which runs the actuator models (:258 ->
_apply_actuator_model, applied_torque set at :1901) and then set_dof_actuation_forces (:260). Interval events run ONCE PER CONTROL STEP,
after the loop (manager_based_rl_env.py:234-235); reset events in _reset_idx. The only manager code per physics step is the action term's
apply_actions, which is task specific. So the term WRAPS the robot's write_data_to_sim (an attribute on that one instance, set at the
event's first call): the friction is written FIRST, while data.applied_torque still holds the previous physics step's torque, then the
original runs (actuators -> actuation forces), then sim.step. Independent of the action term and the actuator classes. env.reset() also
calls scene.write_data_to_sim (envs/manager_based_env.py:375) without a physics step: the write is skipped there (it fires only when
env._sim_step_counter moved), so it happens exactly once per physics step.

THE WRITE AND ITS COST. PhysX's joint friction is a CPU property: the getter allocates its tensor on device -1 = the CPU
(omni.physics.tensors impl/api.py:1127), the setter takes the FULL (num_envs, num_dofs, 3) tensor plus env indices and cannot set a
subset of DOFs (api.py:1408-1445, its note); Isaac Lab's own writer moves every buffer to the CPU (.cpu(), articulation.py:922-945) and
does a full get first. This term does no get: per write it fills a (N, J, 3) device buffer from the three base buffers, puts the
table's columns on it, copies it ONCE to a pinned CPU buffer (a device -> host copy that waits for the stream: 4096 envs x 27 joints x 3
float32 = 1.3 MB) and calls set_dof_friction_properties ONCE over all envs. Measured 2026-12-07 (scripts/adr/smoke_adr.py cost runs): the
setter with ONE env index 0.009 ms, the full getter ~1-2 us per env (0.012 ms at 16 envs, 0.06-0.13 ms at 64). The setter over ALL envs
is NOT measured; if it scales like the getter it is ~4-8 ms per physics step at 4096 envs (x4 per control step), plus PhysX's upload of
the changed joints at the next simulate. scripts/stick/speed_load.py measures it (off / physics / control).
period "control": the write only at the FIRST physics step of each control step (the torque of the step before it; 1/decimation of
the cost, Fs held for the control step).

  stick_load        reset event: per env per joint mu ~ U(lo_j, hi_j) for the resetting envs, those envs' next write uses tau_m = 0; at
                    its first call it creates the state (StickLoad) and installs the hook. Proof line at its first call and every
                    PROOF_EVERY calls: mu drawn (min / mean / max, L-R correlation), writes vs physics steps, ms per write, the added
                    friction mu |tau_m| of the last write, PhysX read back = the last written tensor on the envs not reset in this call.
  load_friction     the law on plain tensors.
  install_stick_load(asset, joint_ids, lo, hi, ...)   the hook without an env (the gantry replay): StickLoad.set_mu sets mu directly.

Next to the load term the stick event's own proof line (reset mode) and any PhysX read of the friction show Fs0 + mu |tau_m|, not Fs0;
mdp/adr.py's proof reads only the rows it has just written (the base). The ADR's cached full friction tensor (mdp/adr.py _physx) is
written for the resetting envs' rows only, each of whose table columns it rewrites: the load term never touches a column it keeps.
"""
from __future__ import annotations

import time

import torch
from isaaclab.managers import SceneEntityCfg

from . import stick as ST

__all__ = ["load_friction", "StickLoad", "install_stick_load", "find_stick_load", "stick_load"]

PROOF_EVERY = 500
PERIODS = ("physics", "control")


def load_friction(static0: torch.Tensor, fs0: torch.Tensor, tau: torch.Tensor, mu: torch.Tensor, static_ratio: float = 1.0):
    """-> (static, dynamic) = (static0 + static_ratio mu |tau|, Fs0 + mu |tau|), elementwise; mu = 0 returns (static0, Fs0) bit for bit"""
    add = mu * torch.nan_to_num(tau, nan=0.0).abs()
    return static0 + float(static_ratio) * add, fs0 + add


class StickLoad:
    """the per-env state of the load term and its once-per-physics-step write (module doc)"""

    def __init__(self, asset, joint_ids: list, lo: torch.Tensor, hi: torch.Tensor, static_ratio: float = 1.0, period: str = "physics",
                 due=None):
        assert period in PERIODS, f"[stick load] period {period!r} not in {PERIODS}"
        assert float(static_ratio) >= 1.0, f"[stick load] static_ratio >= 1 (static >= dynamic), got {static_ratio}"
        assert len(joint_ids) == len(set(joint_ids)) == len(lo) == len(hi), "[stick load] one (lo, hi) per joint, no joint twice"
        self.asset, self.period, self.due = asset, period, due
        self.static_ratio = float(static_ratio)
        n, J = asset.data.applied_torque.shape
        dev = asset.data.applied_torque.device
        self.n, self.J, self.device = n, J, dev
        self.jids = [int(j) for j in joint_ids]
        self.jt = torch.as_tensor(self.jids, device=dev, dtype=torch.long)
        self.lo, self.hi = lo.float().cpu(), hi.float().cpu()
        self.mu = torch.zeros(n, len(self.jids), device=dev)
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)              # tau_m = 0 at the next write (after a reset)
        self.fp = torch.zeros(n, J, 3, device=dev)                            # static, dynamic, viscous (the PhysX layout)
        self.fp_cpu = torch.zeros(n, J, 3, pin_memory=torch.device(dev).type == "cuda")
        self.idx = torch.arange(n, dtype=torch.int32)                         # every env, CPU (the setter's index type)
        self.writes, self.t_write, self.calls = 0, 0.0, 0
        self.last_counter = None

    def draw(self, env_ids: torch.Tensor, generator: torch.Generator | None = None):
        """mu ~ U(lo_j, hi_j) for env_ids (CPU draw), and their next write uses tau_m = 0"""
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self.mu[ids] = ST.draw_stick_fs(self.lo, self.hi, len(ids), generator).to(self.device)
        self.fresh[ids] = True

    def set_mu(self, env_ids, mu: torch.Tensor):
        """mu (len(env_ids), k) exactly (the gantry replay); those envs' next write uses tau_m = 0"""
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        assert bool((torch.as_tensor(mu) >= 0).all()), "[stick load] mu >= 0"
        self.mu[ids] = torch.as_tensor(mu, dtype=torch.float32).to(self.device)
        self.fresh[ids] = True

    def write(self):
        """Fs = Fs0 + mu |tau_m| on the table's joints, every other joint and column = the base buffers, into PhysX for every env"""
        t0 = time.perf_counter()
        d = self.asset.data
        tau = d.applied_torque[:, self.jt].masked_fill(self.fresh.unsqueeze(1), 0.0)       # the previous physics step's motor torque
        st, dy = load_friction(d.joint_friction_coeff[:, self.jt], d.joint_dynamic_friction_coeff[:, self.jt], tau, self.mu, self.static_ratio)
        fp = self.fp
        fp[..., 0] = d.joint_friction_coeff
        fp[..., 1] = d.joint_dynamic_friction_coeff
        fp[..., 2] = d.joint_viscous_friction_coeff
        fp[:, self.jt, 0] = st
        fp[:, self.jt, 1] = dy
        self.fp_cpu.copy_(fp)                                                  # ONE device -> host copy (waits for the stream)
        self.asset.root_physx_view.set_dof_friction_properties(self.fp_cpu, indices=self.idx)
        self.fresh.fill_(False)
        self.writes += 1
        self.t_write += time.perf_counter() - t0


def find_stick_load(asset) -> StickLoad | None:
    return getattr(asset, "_stick_load", None)


def install_stick_load(asset, joint_ids: list, lo: torch.Tensor, hi: torch.Tensor, static_ratio: float = 1.0, period: str = "physics",
                       due=None) -> StickLoad:
    """create the state and wrap asset.write_data_to_sim ONCE: the load write (when due() says so; None = at every call), then the
    original. -> the state (also asset._stick_load)"""
    assert find_stick_load(asset) is None, "[stick load] already installed on this articulation"
    s = StickLoad(asset, joint_ids, lo, hi, static_ratio, period, due)
    orig = asset.write_data_to_sim

    def write_data_to_sim_with_load():
        if s.due is None or s.due():
            s.write()
        orig()

    write_data_to_sim_with_load.__wrapped__ = orig
    asset.write_data_to_sim = write_data_to_sim_with_load
    asset._stick_load = s
    return s


def _due(env, s: StickLoad):
    """physics: once per physics step (env._sim_step_counter moved since the last write; not at env.reset()'s write_data_to_sim);
    control: and only at the first physics step of a control step"""
    dec = int(env.cfg.decimation)

    def due() -> bool:
        c = int(env._sim_step_counter)
        if c == s.last_counter or (s.period == "control" and (c - 1) % dec != 0):
            return False
        s.last_counter = c
        return True
    return due


def _mmm(x: torch.Tensor, fmt: str = "{:.3f}") -> str:
    x = x.detach().float().reshape(-1)
    return "/".join(fmt.format(float(v)) for v in (x.min(), x.mean(), x.max())) if x.numel() else "-"


def _proof(env, s: StickLoad, names: list, ids: torch.Tensor):
    mu = s.mu.detach().cpu()
    parts = []
    for i, n in enumerate(names):
        t = f"{n.replace('_joint', '')} {_mmm(mu[:, i])}"
        if n.startswith("left_") and ("right_" + n[5:]) in names and s.n >= 3:
            a, b = mu[:, i], mu[:, names.index("right_" + n[5:])]
            if float(a.std()) > 1e-12 and float(b.std()) > 1e-12:
                t += f" (L-R corr {float(torch.corrcoef(torch.stack([a, b]))[0, 1]):+.2f})"
        parts.append(t)
    line = (f"[stick load] call {s.calls}, {len(ids)} envs drawn; mu over {s.n} envs (min/mean/max): " + "; ".join(parts)
            + f"; period {s.period}, static {s.static_ratio:g} x dynamic; {s.writes} writes in {int(getattr(env, '_sim_step_counter', 0))} "
            f"physics steps")
    if s.writes:
        keep = torch.ones(s.n, dtype=torch.bool)
        keep[ids.cpu()] = False                              # this call's envs were just rewritten by the base writer (reset)
        live = s.asset.root_physx_view.get_dof_friction_properties()
        err = float((live[keep] - s.fp_cpu[keep]).abs().max()) if bool(keep.any()) else 0.0
        add = (s.fp_cpu[:, s.jids, 1] - s.asset.data.joint_dynamic_friction_coeff[:, s.jt].cpu())[keep]
        line += (f", {s.t_write / s.writes * 1e3:.3f} ms per write; last write's mu |tau_m| (Nm, min/mean/max) "
                 + "; ".join(f"{n.replace('_joint', '')} {_mmm(add[:, i])}" for i, n in enumerate(names))
                 + f"; PhysX read back = the last write on {int(keep.sum())} envs: max |diff| {err:.1e}")
    print(line, flush=True)


def stick_load(env, env_ids, mu_range_per_joint: dict, static_ratio: float = 1.0, period: str = "physics",
               asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """reset event: mu ~ U(lo_j, hi_j) per env per joint for the resetting envs (module doc); installs the hook at the first call"""
    asset = env.scene[asset_cfg.name]
    s = find_stick_load(asset)
    if s is None:
        assert ST._isaac_sim_major() >= 5, "[stick load] Isaac Sim >= 5 needed: below 5 PhysX reads joint friction as a unitless coefficient"
        jids, lo, hi = ST._table_ids(asset, mu_range_per_joint)
        s = install_stick_load(asset, jids, lo, hi, static_ratio, period)
        s.due = _due(env, s)
        s.last_counter = int(env._sim_step_counter)          # no write until the next physics step (not at env.reset()'s write)
        env._stick_load = s
        print(f"[stick load] {asset_cfg.name}.write_data_to_sim wrapped: Fs = Fs0 + mu |tau_m| on {list(mu_range_per_joint)}, written "
              f"{'every physics step' if period == 'physics' else 'at the first physics step of every control step'} before the actuator "
              f"models (tau_m = the previous physics step's applied torque)", flush=True)
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs)
    ids = torch.as_tensor(env_ids).long()
    s.draw(ids)
    s.calls += 1
    if s.calls == 1 or s.calls % PROOF_EVERY == 0:
        _proof(env, s, list(mu_range_per_joint), ids)
