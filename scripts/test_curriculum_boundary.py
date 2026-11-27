"""test_curriculum_boundary.py -- the episode-boundary trigger of the walk curricula: the bug of s6 seed 7 (2026-11-27) and its fix.

The bug: four curricula (lm7m encoder_offset_ladder, lm7u tracking_std_levels, curriculums lin_vel_cmd_levels / ang_vel_cmd_levels)
checked `common_step_counter % max_episode_length == 0`. Isaac Lab calls a curriculum only on steps where at least one env resets, and
when episodes end by time-out each env resets at a fixed phase set by rsl_rl's random initial episode length. No env on the boundary
phase -> the test is never true -> every such ladder stays at its first level for the whole run (s6 seed 7: enc_ladder 0.015 and
track_std 0.15 for 4000 iterations, no '[enc_ladder]' line in either band's log). The fix: curriculums.episode_boundary_due.

No simulator: the REAL modules are loaded (the fixed ones from the working tree, the old ones from git PRE_FIX) with stubbed isaaclab
imports, and a stub env replays Isaac Lab's reset pattern (every env times out at its own phase; a curriculum runs only on a step with
resets, plus the resume call compute(env_ids=None) at the first step).
  1. the bug, reproduced: no env on phase 0 -> the old code never climbs any of the four ladders (and its predicate is never true)
  2. the fix on the same envs: all four ladders climb to the top, each check at most one episode after its boundary
  3. no change where the old trigger worked: an env on phase 0 -> old and new give the same value on every call, step for step
  4. the helper itself: fires on the boundary step, once per boundary, once after a jump over several boundaries, keys independent
  5. how often a run is hit: P(no env on the boundary phase) at N 8192, T 3000 = (1 - 1/T)^N ~ exp(-N/T) = 6.5 %
Usage: ~/miniconda3/envs/isaacsim/bin/python -I scripts/test_curriculum_boundary.py   -> "ALL PASS"
"""
import contextlib
import importlib.util
import io
import math
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
MDP = REPO / "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/mdp"
PRE_FIX = "aaab100"                     # aspired/training before the fix (the code s6 trained with: the exact-step test)
FAILS = []


def check(c, msg):
    print(("  ok  " if c else "  FAIL ") + msg)
    if not c:
        FAILS.append(msg)


# ── loading: stubbed isaaclab, the new modules in a package (lm7m / lm7u import .curriculums), the old ones from git ──────────────
def stub_isaaclab():
    m = {n: types.ModuleType(n) for n in ("isaaclab", "isaaclab.managers", "isaaclab.envs", "isaaclab.utils", "isaaclab.utils.math")}
    m["isaaclab.managers"].SceneEntityCfg = lambda name, **kw: SimpleNamespace(name=name, **kw)
    for f in ("euler_xyz_from_quat", "quat_apply", "quat_apply_inverse", "wrap_to_pi", "yaw_quat"):
        setattr(m["isaaclab.utils.math"], f, lambda *a, **k: None)
    sys.modules.update(m)


def load_new():
    pkg = types.ModuleType("mdp_new"); pkg.__path__ = [str(MDP)]; sys.modules["mdp_new"] = pkg
    out = {}
    for n in ("curriculums", "lm7m", "lm7u"):
        spec = importlib.util.spec_from_file_location(f"mdp_new.{n}", MDP / f"{n}.py")
        mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
        out[n] = mod
    return out


def load_old():
    out = {}
    for n in ("curriculums", "lm7m", "lm7u"):
        src = subprocess.check_output(["git", "-C", str(REPO), "show", f"{PRE_FIX}:{(MDP / f'{n}.py').relative_to(REPO)}"], text=True)
        assert "episode_boundary_due" not in src, f"{PRE_FIX} already has the fix in {n}.py"
        mod = types.ModuleType(f"old_{n}"); mod.__file__ = f"{PRE_FIX}:{n}.py"
        exec(compile(src, mod.__file__, "exec"), mod.__dict__)
        out[n] = mod
    return out


# ── the stub env: Isaac Lab's reset pattern ─────────────────────────────────────────────────────────────────────────────────────
T, T_S, N, S0, STEPS = 100, 2.0, 40, 1037, 3000      # episode steps / seconds, envs, first step (a resumed counter), steps run
W = {"track_lin_vel_xy": 8.0, "track_ang_vel_z": 5.0, "track_vx": -2.0}


def make_env():
    terms = {n: SimpleNamespace(weight=w, params={"std": 0.15}) for n, w in W.items()}
    sums = {"track_lin_vel_xy": torch.full((N,), 50.0),    # 25 /s > gate 0.5 x 8 and 0.8 x 8: every gate passes
            "track_ang_vel_z": torch.full((N,), 40.0),     # 20 /s > 0.8 x 5
            "track_vx": torch.full((N,), -1.0)}            # no-decay q = -1 / (2 s x -2) = 0.25, constant -> never decays
    rm = SimpleNamespace(_episode_sums=sums, get_term_cfg=lambda n: terms[n])
    ev = {"encoder_offset": SimpleNamespace(params={"offset_range": (-0.015, 0.015)})}
    cmd = SimpleNamespace(cfg=SimpleNamespace(ranges=SimpleNamespace(lin_vel_x=[-0.5, 0.5], lin_vel_y=[-0.5, 0.5], ang_vel_z=[-0.4, 0.4]),
                                              limit_ranges=SimpleNamespace(lin_vel_x=[-1.0, 1.0], lin_vel_y=[-1.0, 1.0], ang_vel_z=[-1.0, 1.0])))
    return SimpleNamespace(common_step_counter=S0, max_episode_length=T, max_episode_length_s=T_S, num_envs=N, device="cpu",
                           reward_manager=rm, event_manager=SimpleNamespace(get_term_cfg=lambda n: ev[n]),
                           termination_manager=SimpleNamespace(time_outs=torch.ones(N, dtype=torch.bool)),
                           command_manager=SimpleNamespace(get_term=lambda n: cmd))


ENC = dict(levels=(0.015, 0.018, 0.022, 0.026, 0.032, 0.038), survive_frac=0.9, gate_frac=None, min_hold_steps=300,
           hold_until_step=S0 + 250, nodecay_term="track_vx", nodecay_tol=1.25)      # s6's ladder, scaled to T = 100


def run(mods, phases):
    """play STEPS steps; env i times out whenever step % T == phases[i]. Returns {curriculum: [(step, value) per call]} and the
    steps on which a curriculum was computed (= steps with resets)."""
    env = make_env()
    calls = {"enc": [], "std": [], "lin": [], "ang": []}
    terms = {"enc": lambda e, ids: mods["lm7m"].encoder_offset_ladder(e, ids, **ENC),
             "std": lambda e, ids: mods["lm7u"].tracking_std_levels(e, ids, levels=(0.15, 0.10, 0.05)),
             "lin": lambda e, ids: mods["curriculums"].lin_vel_cmd_levels(e, ids),
             "ang": lambda e, ids: mods["curriculums"].ang_vel_cmd_levels(e, ids)}
    reset_steps = []
    with contextlib.redirect_stdout(io.StringIO()):
        for k, f in terms.items():                       # the resume path: compute(env_ids=None) once at the first step
            calls[k].append((S0, float(f(env, slice(None)))))
        for step in range(S0 + 1, S0 + STEPS):
            env.common_step_counter = step
            ids = torch.nonzero(phases == step % T).squeeze(-1)
            if len(ids) == 0:                            # ManagerBasedRLEnv.step: `if len(reset_env_ids) > 0` -> _reset_idx -> curricula
                continue
            reset_steps.append(step)
            for k, f in terms.items():
                calls[k].append((step, float(f(env, ids))))
    return calls, reset_steps


def changes(seq):
    """(step, new value) wherever the returned value changes"""
    return [(s, v) for (s, v), (_, p) in zip(seq[1:], seq[:-1]) if v != p]


def main():
    stub_isaaclab()
    new, old = load_new(), load_old()
    g = torch.Generator().manual_seed(7)
    stuck = torch.randint(1, T, (N,), generator=g)             # no env on phase 0: the seed-7 case
    normal = stuck.clone(); normal[0] = 0                     # one env on phase 0: the case where the old test worked
    top = {"enc": 0.038, "std": 0.05, "lin": 1.0, "ang": 1.0}
    first = {"enc": 0.015, "std": 0.15, "lin": 0.5, "ang": 0.4}

    print("1. the bug, reproduced (old code, no env on phase 0)")
    calls, resets = run(old, stuck)
    check(not any(s % T == 0 for s in resets), f"no reset ever lands on a boundary step ({len(resets)} reset steps, phases {sorted(set(stuck.tolist()))[:6]}...)")
    for k in calls:
        check(abs(calls[k][-1][1] - first[k]) < 1e-6 and not changes(calls[k]), f"old {k}: frozen at its first level {first[k]} for all {STEPS} steps")

    print("2. the fix on the same envs (new code)")
    calls, _ = run(new, stuck)
    for k in calls:
        ch = changes(calls[k])
        late = [s - (s // T) * T for s, _ in ch]
        check(math.isclose(calls[k][-1][1], top[k], abs_tol=1e-6) and ch and max(late) < T,   # values are float32 tensors
              f"new {k}: climbs to {top[k]} ({len(ch)} steps up, each {min(late)}..{max(late)} steps after its boundary)")

    print("3. no change where the old trigger worked (an env on phase 0)")
    c_old, _ = run(old, normal)
    c_new, _ = run(new, normal)
    for k in c_old:
        check(c_old[k] == c_new[k] and changes(c_old[k]),
              f"{k}: old and new identical on all {len(c_old[k])} calls; climbs at steps {[s for s, _ in changes(c_old[k])][:6]}")

    print("4. episode_boundary_due itself")
    due = new["curriculums"].episode_boundary_due
    e = SimpleNamespace(common_step_counter=500, max_episode_length=100)
    r = [due(e, "a")]                                   # first call exactly on a boundary -> fires (as the old test did)
    e.common_step_counter = 500; r.append(due(e, "a"))  # same step again -> no
    e.common_step_counter = 557; r.append(due(e, "a"))  # inside the episode -> no
    e.common_step_counter = 731; r.append(due(e, "a"))  # jumped over 600 and 700 -> fires once
    e.common_step_counter = 760; r.append(due(e, "a"))  # -> no (next is 800)
    e.common_step_counter = 800; r.append(due(e, "a"))  # -> yes
    check(r == [True, False, False, True, False, True], f"one key: {r} == [True, False, False, True, False, True]")
    e2 = SimpleNamespace(common_step_counter=1030, max_episode_length=100)
    r2 = [due(e2, "x")]; e2.common_step_counter = 1100; r2 += [due(e2, "x"), due(e2, "y")]
    check(r2 == [False, True, True], f"first call mid-episode waits for the next boundary; a second key is independent: {r2}")

    print("5. how often a run is hit (N 8192 envs, T 3000 steps)")
    n_env, t_ep, draws = 8192, 3000, 4000
    g = torch.Generator().manual_seed(0)
    hit = sum(int(not (torch.randint(0, t_ep, (n_env,), generator=g) == 0).any()) for _ in range(draws)) / draws
    p = (1 - 1 / t_ep) ** n_env
    check(abs(hit - p) < 0.015, f"P(no env on the boundary phase) = (1 - 1/T)^N = {p:.4f} ~ exp(-N/T) = {math.exp(-n_env / t_ep):.4f}; "
                                f"{draws} draws: {hit:.4f}")

    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL(S)")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
