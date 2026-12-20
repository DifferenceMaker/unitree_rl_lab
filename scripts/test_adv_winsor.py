#!/usr/bin/env python3
"""GuardedPPO's advantage clamp (2026-12-17): pure-torch test, no simulator.
Run: ~/miniconda3/envs/isaacsim/bin/python scripts/test_adv_winsor.py

Builds a GuardedPPO without its constructor (only what compute_returns reads) on a fake rollout with ONE runaway
reward, and checks: (1) k = None reproduces rsl_rl's advantages exactly, (2) the returns (the critic's targets) are
identical with and without the clamp, (3) without the clamp the bulk of the batch is crushed, with it the bulk keeps
its spread, (4) the clamped fraction is small and reported, (5) per-mini-batch mode leaves the advantage un-normalised.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/agents"))
from guarded_ppo import GuardedPPO  # noqa: E402
from rsl_rl.algorithms.ppo import PPO  # noqa: E402

T, N = 24, 1024


def make(k, per_mb=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    rewards = torch.randn(T, N, 1, generator=g) * 0.5 + 1.0
    rewards[10, 7, 0] = -2.0e4                       # one runaway step: action_rate at abs(mu) ~ 200
    values = torch.randn(T, N, 1, generator=g) * 0.3 + 20.0
    alg = object.__new__(GuardedPPO)                 # no constructor: compute_returns reads only the fields below
    alg.storage = SimpleNamespace(num_transitions_per_env=T, rewards=rewards, values=values,
                                  dones=torch.zeros(T, N, 1, dtype=torch.bool), returns=torch.zeros(T, N, 1), advantages=None)
    alg.critic = lambda obs: torch.full((N, 1), 20.0)
    alg.gamma, alg.lam = 0.99, 0.95
    alg.normalize_advantage_per_mini_batch = per_mb
    alg.adv_winsor_k = k
    alg._adv_clamped_frac = 0.0
    return alg


def bulk_std(adv):
    a = adv.reshape(-1)
    dev = (a - a.median()).abs()
    return float(a[dev <= dev.kthvalue(int(0.999 * a.numel())).values].std())


fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")


off, on = make(None), make(10.0)
ref = make(None)
PPO.compute_returns(ref, None)                       # rsl_rl's own
off.compute_returns(None)
on.compute_returns(None)
check("k = None is rsl_rl's advantage, bit for bit", torch.equal(off.storage.advantages, ref.storage.advantages))
check("returns identical with and without the clamp", torch.equal(on.storage.returns, off.storage.returns))
b_off, b_on = bulk_std(off.storage.advantages), bulk_std(on.storage.advantages)
check("without the clamp the bulk is crushed", b_off < 0.1, f"bulk std {b_off:.4f}")
check("with the clamp the bulk keeps its spread", 0.5 < b_on < 1.1, f"bulk std {b_on:.4f}")
check("largest normalised advantage is bounded", float(on.storage.advantages.abs().max()) < 15.0,
      f"max abs {float(on.storage.advantages.abs().max()):.1f} (off: {float(off.storage.advantages.abs().max()):.1f})")
check("clamped fraction reported and small", 0.0 < on._adv_clamped_frac < 0.02, f"{on._adv_clamped_frac:.4f}")
check("normalised: mean 0, std 1", abs(float(on.storage.advantages.mean())) < 1e-4 and abs(float(on.storage.advantages.std()) - 1) < 1e-3)
pm = make(10.0, per_mb=True)
pm.compute_returns(None)
raw = pm.storage.returns - pm.storage.values
check("per-mini-batch mode: clamped but not normalised", float(pm.storage.advantages.min()) > float(raw.min())
      and abs(float(pm.storage.advantages.median()) - float(raw.median())) < 1e-5)
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
