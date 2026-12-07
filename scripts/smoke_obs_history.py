"""Observation-history smoke IN ISAAC (2026-12-07): a tiny headless env (16 envs, a few dozen steps, no runner.learn, no wandb).
Builds the task exactly as scripts/rsl_rl/train.py does (hydra_task_config; the job's edit_raw via QUEUE_JOB_JSON, e.g.
s8_hist_env_cfg.study_s8_hist(self, history_length=5, ...)), then -- SMOKE ONLY -- turns the policy group's noise off and adds a
group "policy_frame" = the same six terms with NO history, so the real ObservationManager produces, at every step, both the one
frame and the stacked vector from the same state. Checks:
  1. widths: policy = 90 x H, policy_frame = 90, critic unchanged; the env's joint order (printed, = the test's mirror fixture).
  2. the warm start through train.py's own call: an OnPolicyRunner on this env, maybe_load_with_history(parent checkpoint).
  3. the mirror map on the live env: the policy map = the policy_frame map repeated per frame.
  4. a rollout driven by the EXPANDED actor with forced time-outs (envs 0-3 at step 10, envs 2, 5 at step 11, env 7 at 25):
     parent(policy_frame) == expanded(policy) on the real observations; the stacked vector = the deploy stacker (MovementModule
     TermHistory, --arp) fed the same frames with a reset wherever the env reset, bit for bit; right after a reset each term block
     = H copies of the frame.
  5. writes <out>/model_<it>.pt (the expanded checkpoint), <out>/params/{agent,deploy}.yaml, <out>/rollout.pt (frames, stacks,
     dones, parent / expanded actions) for the ONNX check.
Usage (one Isaac process; PYTHONPATH = this checkout's source/unitree_rl_lab):
  QUEUE_JOB_JSON=<hist job json> python scripts/smoke_obs_history.py --ckpt <parent model.pt> --arp <Aspired_Robot_Project> --out <dir>
"""
import argparse
import copy
import os
import sys

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", default="Unitree-H1_2-LM7U")
p.add_argument("--num_envs", type=int, default=16)
p.add_argument("--steps", type=int, default=40)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--ckpt", required=True)
p.add_argument("--arp", required=True)
p.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(p)
args, hydra_args = p.parse_known_args()
args.headless = True
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from importlib.metadata import version  # noqa: E402

import unitree_rl_lab  # noqa: E402
import unitree_rl_lab.tasks  # noqa: E402,F401
from unitree_rl_lab.tasks.locomotion.mdp import symmetry  # noqa: E402
from unitree_rl_lab.utils import history_warmstart as HW  # noqa: E402
from unitree_rl_lab.utils.export_deploy_cfg import export_deploy_cfg  # noqa: E402

sys.path.insert(0, os.path.join(args.arp, "MovementModule", "main"))
from policy_contract import TermHistory  # noqa: E402

FAILS = []


def check(c, msg):
    print(("  ok  " if c else "  FAIL ") + msg, flush=True)
    if not c:
        FAILS.append(msg)


@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    print(f"[smoke] unitree_rl_lab from {list(unitree_rl_lab.__path__)}; QUEUE_JOB_JSON={os.environ.get('QUEUE_JOB_JSON')}", flush=True)
    agent_cfg.seed = args.seed
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args.device if args.device is not None else env_cfg.sim.device
    P = env_cfg.observations.policy
    H = int(P.history_length or 1)
    assert H > 1, "the job must give the policy group a history (study_s8_hist / gene_obs_history)"
    # SMOKE ONLY: noise off (both groups deterministic) + the one-frame twin group
    P.enable_corruption = False
    F = copy.deepcopy(P)
    F.history_length = None
    env_cfg.observations.policy_frame = F
    env = gym.make(args.task, cfg=env_cfg, render_mode=None)
    base = env.unwrapped
    om = base.observation_manager
    print("1. widths", flush=True)
    names, frame, hist = HW.policy_history_spec(base)
    pw = om.group_obs_term_dim["policy"]
    fw = om.group_obs_term_dim["policy_frame"]
    check(sum(frame) == 90 and hist == [H] * 6 and sum(int(np.prod(d)) for d in pw) == 90 * H,
          f"policy {names} frame {frame} x {hist} = {sum(int(np.prod(d)) for d in pw)}")
    check(sum(int(np.prod(d)) for d in fw) == 90, "policy_frame = 90")
    check(sum(int(np.prod(d)) for d in om.group_obs_term_dim["critic"]) == 120, "critic = 120 (unchanged)")
    print(f"        joint order: {base.scene['robot'].data.joint_names[:27]}", flush=True)

    print("2. warm start (train.py's call) on an OnPolicyRunner", flush=True)
    venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, version("rsl-rl-lib"))
    runner = OnPolicyRunner(venv, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    loaded = HW.maybe_load_with_history(base, runner, args.ckpt)
    ck = torch.load(args.ckpt, map_location=runner.device, weights_only=False)
    check(loaded and runner.current_learning_iteration == ck["iter"], f"maybe_load_with_history -> iteration {runner.current_learning_iteration}")
    actor = runner.alg.actor.eval()
    parent = HW.parent_actor_from(actor, ck["actor_state_dict"])

    print("3. the mirror map on the live env", flush=True)
    maps = symmetry._build(base)
    pp, ps = maps["policy"]
    fp, fs = maps["policy_frame"]
    ok, o1, o5 = True, 0, 0
    for d in frame:
        for f in range(H):
            ok &= torch.equal(pp[o5 + f * d:o5 + (f + 1) * d], fp[o1:o1 + d] - o1 + o5 + f * d) and torch.equal(ps[o5 + f * d:o5 + (f + 1) * d], fs[o1:o1 + d])
        o1, o5 = o1 + d, o5 + H * d
    check(ok and pp.numel() == 90 * H, f"policy map ({pp.numel()}) = the one-frame map repeated per frame")

    print("4. rollout with forced resets", flush=True)
    force = {10: [0, 1, 2, 3], 11: [2, 5], 25: [7]}
    obs = venv.get_observations()
    frames, stacks, dones, a_par, a_exp = [], [], [], [], []
    done = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
    for t in range(args.steps):
        with torch.no_grad():
            ae = HW.actor_action(actor, obs["policy"])
            ap = HW.actor_action(parent, obs["policy_frame"])
        frames.append(obs["policy_frame"].clone()); stacks.append(obs["policy"].clone()); dones.append(done.clone())
        a_par.append(ap.clone()); a_exp.append(ae.clone())
        if t + 1 in force:                                       # time-out at the NEXT step: reset inside env.step
            base.episode_length_buf[force[t + 1]] = base.max_episode_length
        obs, _rew, done, _extras = venv.step(ae)
        done = done.bool()
    frames, stacks, dones = torch.stack(frames).cpu(), torch.stack(stacks).cpu(), torch.stack(dones).cpu()
    a_par, a_exp = torch.stack(a_par).cpu(), torch.stack(a_exp).cpu()
    gap = float((a_par - a_exp).abs().max())
    check(gap < 1e-5, f"real observations, {args.steps} steps x {base.num_envs} envs: max |parent(frame) - expanded(stack)| = {gap:.2e} "
                      f"(< 1e-5; |a| up to {float(a_par.abs().max()):.2f})")
    resets = {t: torch.nonzero(dones[t]).flatten().tolist() for t in range(args.steps) if dones[t].any()}
    print(f"        resets seen (obs index -> envs): {resets}", flush=True)
    check(all(set(force[k]) <= set(resets.get(k, [])) for k in force), "every forced time-out reset its envs")
    # the deploy stacker, env by env, on the same frames
    ok_bits, ok_first = True, True
    for e in range(base.num_envs):
        ths = [TermHistory(h, d) for d, h in zip(frame, hist)]
        for t in range(args.steps):
            if t == 0 or dones[t, e]:
                for th in ths:
                    th.reset()
            f = frames[t, e].numpy()
            parts, a = [], 0
            for th, d in zip(ths, frame):
                parts.append(th.push(f[a:a + d]))
                a += d
            dep = np.concatenate(parts)
            ok_bits &= np.array_equal(dep.view(np.uint32), stacks[t, e].numpy().view(np.uint32))
            if dones[t, e]:
                a, o = 0, 0
                for d, h in zip(frame, hist):
                    ok_first &= torch.equal(stacks[t, e, o:o + d * h].reshape(h, d), frames[t, e, a:a + d].expand(h, d))
                    a, o = a + d, o + d * h
    check(ok_bits, f"deploy TermHistory stack == Isaac's policy observation, bit for bit, every env and step ({args.steps} x {base.num_envs})")
    check(ok_first and len(resets) > 0, "right after every reset: each term block = H copies of the first frame")
    ok_shift = True
    for t in range(1, args.steps):
        for e in range(base.num_envs):
            if dones[t, e]:
                continue
            o = 0
            for d, h in zip(frame, hist):
                ok_shift &= torch.equal(stacks[t, e, o:o + d * (h - 1)], stacks[t - 1, e, o + d:o + d * h])
                o += d * h
    check(ok_shift, "between resets: slots 0..H-2 of step t = slots 1..H-1 of step t-1 (oldest first)")

    print("5. artefacts", flush=True)
    os.makedirs(os.path.join(args.out, "params"), exist_ok=True)
    sd = runner.alg.save()
    sd["iter"], sd["infos"] = runner.current_learning_iteration, None
    torch.save(sd, os.path.join(args.out, f"model_{runner.current_learning_iteration}.pt"))
    dump_yaml(os.path.join(args.out, "params", "agent.yaml"), agent_cfg)
    export_deploy_cfg(base, args.out)
    torch.save({"frames": frames, "stacks": stacks, "dones": dones, "a_par": a_par, "a_exp": a_exp, "frame": frame, "hist": hist},
               os.path.join(args.out, "rollout.pt"))
    print(f"        wrote {args.out}", flush=True)
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
