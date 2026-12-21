# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""


import gymnasium as gym
import pathlib
import sys

sys.path.insert(0, f"{pathlib.Path(__file__).parent.parent}")
from list_envs import import_packages  # noqa: F401

sys.path.pop(0)

tasks = []
for task_spec in gym.registry.values():
    if "Unitree" in task_spec.id and "Isaac" not in task_spec.id:
        tasks.append(task_spec.id)

import argparse

import argcomplete

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, choices=tasks, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
parser.add_argument(
    "--resume_curriculum", action="store_true", default=False,
    help="After a warmstart load, set env.common_step_counter = loaded_iteration * num_steps_per_env so every "
         "curriculum term (push_velocity, sustained_push, ik_workspace) resumes at the PARENT's level instead of "
         "restarting from warmup under a critic that was fitted at the parent's level (p14e, 2026-09-21).")
parser.add_argument(
    "--curriculum_step_offset", type=int, default=None,
    help="Explicit env.common_step_counter to start from; overrides the value --resume_curriculum derives.")
parser.add_argument(
    "--critic_warmup_iters", type=int, default=0,
    help="Critic-only phase: for the first N PPO iterations the actor's gradients (policy net and std) are dropped "
         "before the optimizer step, so the loaded critic re-fits the new reward ledger before the actor moves. "
         "Requires GuardedPPO (agent.algorithm.class_name). p14e, 2026-09-21.")
parser.add_argument(
    "--clip_actions", type=float, default=None,
    help="Clamp the policy's raw action to [-c, c] before env.step (the rsl_rl wrapper's clip_actions). The env then "
         "sees the clipped action, so action_rate and the last_action observation are bounded; PPO still stores the "
         "unclipped sample for the log-probability. A hydra override cannot set it (the cfg default is None and the "
         "type check refuses a float), hence this argument. Critic blow-up proof round 2, 2026-12-21.")
parser.add_argument(
    "--reinit_critic", action="store_true", default=False,
    help="After a warmstart load, DISCARD the parent's critic: re-initialise every nn.Linear in it and wipe its "
         "Adam state (actor untouched). Pair with --critic_warmup_iters. p14e_critic_reinit, 2026-09-21.")
parser.add_argument(
    "--reset_noise_std", type=float, default=None,
    help="After loading a warmstart checkpoint, reset the policy's action std to this value "
         "(every parameter named *log_std_param* in the actor). 2026-09-15 finding: fixed LR "
         "collapses entropy 11.4 -> 5.9 (std 0.6 -> 0.4) by p13g, and every p14 warmstart "
         "inherited that spent exploration budget -- p14_recovery could not unlearn the javelin "
         "step under two opposite reward changes. A run that must learn something NEW restores "
         "exploration here; a polish run leaves it unset.",
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
argcomplete.autocomplete(parser)
args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Check for minimum supported RSL-RL version."""

import importlib.metadata as metadata
import platform

from packaging import version

# for distributed training, check minimum supported rsl-rl version
RSL_RL_VERSION = "2.3.1"
installed_version = metadata.version("rsl-rl-lib")
if args_cli.distributed and version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    if platform.system() == "Windows":
        cmd = [r".\isaaclab.bat", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    else:
        cmd = ["./isaaclab.sh", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    print(
        f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
        f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
        f"\n\n\t{' '.join(cmd)}\n"
    )
    exit(1)

"""Rest everything follows."""

import gymnasium as gym
import inspect
import os
import shutil
import torch
from datetime import datetime

from rsl_rl.runners import OnPolicyRunner  # TODO: Consider printing the experiment name in the terminal.

# --- Disable rsl_rl's checkpoint upload to wandb cloud ---------------------
# rsl_rl/utils/wandb_utils.py::WandbSummaryWriter.save_model() calls wandb.save()
# on every model_*.pt, which blows the wandb storage quota. We use wandb only for
# metric charts (wandb.log — a separate path, left intact); checkpoints are kept
# locally + committed to aspired-isaac-lab. No-op wandb.save() here at module import
# (BEFORE the runner / WandbSummaryWriter is created at OnPolicyRunner(...) /
# runner.learn()), patching the shared wandb module rsl_rl imports. Lives in-repo
# (reinstall-proof) instead of editing site-packages.
import wandb
wandb.save = lambda *a, **k: None  # disable checkpoint upload; metric logging (wandb.log) untouched
# Belt-and-suspenders: also no-op the WandbSummaryWriter upload methods DIRECTLY, so
# the checkpoint/file upload is killed regardless of whether the installed rsl_rl
# implements them via wandb.save() or wandb.Artifact()/log_artifact() (the impl has
# varied across rsl_rl versions; patching wandb.save alone can miss the artifact path).
# add_scalar / stop (wandb.log / wandb.finish) are untouched -> metric charts still work.
try:
    from rsl_rl.utils.wandb_utils import WandbSummaryWriter
    WandbSummaryWriter.save_model = lambda self, *a, **k: None
    WandbSummaryWriter.save_file = lambda self, *a, **k: None
    print("[wandb-patch] checkpoint upload DISABLED (save_model/save_file no-op'd)")
except Exception as _e:  # defensive: never block training on a patch failure
    print(f"[wandb-patch] WARNING: could not patch WandbSummaryWriter ({_e}); "
          "relying on wandb.save no-op only")

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.export_deploy_cfg import export_deploy_cfg

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False

def _safe_resume(runner, resume_path):
    """Load checkpoint with graceful handling of architecture changes.

    Attempts the normal runner.load() first. If it fails due to optimizer
    state shape mismatch (common when warmstarting after observation/action
    space changes), falls back to loading only the model weights and
    skipping optimizer state — fresh Adam will be re-initialized.

    Returns the checkpoint's rsl_rl `infos` (None when it carries none; the ADR state lives there, mdp/adr.py).
    Raises if model weights themselves can't be loaded.
    """
    import torch

    try:
        return runner.load(resume_path)
    except (RuntimeError, ValueError, KeyError) as e:
        msg = str(e)
        is_optimizer_issue = (
            "optimizer" in msg.lower()
            or "parameter group" in msg.lower()
            or "doesn't match" in msg.lower()
            or "KeyError" in str(type(e).__name__) and "optimizer" in msg
        )
        if not is_optimizer_issue:
            raise
        print(f"[WARN]: Full resume failed ({type(e).__name__}: {msg[:120]}).")
        print(f"[WARN]: Falling back to weights-only load (optimizer will re-init).")

    # Manual model-weights-only load
    ckpt = torch.load(resume_path, map_location=runner.device, weights_only=False)
    if "actor_state_dict" in ckpt:
        runner.alg.actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
        print(f"[INFO]: Loaded actor weights.")
    if "critic_state_dict" in ckpt:
        runner.alg.critic.load_state_dict(ckpt["critic_state_dict"], strict=True)
        print(f"[INFO]: Loaded critic weights.")
    # If the model uses observation normalization, load that too
    if "obs_norm_state_dict" in ckpt and hasattr(runner.alg, "obs_normalizer"):
        runner.alg.obs_normalizer.load_state_dict(ckpt["obs_norm_state_dict"])
        print(f"[INFO]: Loaded observation normalizer state.")
    # Recover iteration count for proper checkpointing later
    if "iter" in ckpt:
        runner.current_learning_iteration = ckpt["iter"]
        print(f"[INFO]: Resuming from iteration {ckpt['iter']}.")
    print(f"[INFO]: Optimizer state SKIPPED (will re-initialize on first step).")
    return ckpt.get("infos")

def _apply_curriculum_offset(env, runner, agent_cfg, args_cli):
    """Resume every curriculum term at the parent's level (p14e).

    All three balance curricula key off ``env.common_step_counter`` (curriculums.py), which
    ManagerBasedRLEnv zeroes ONLY in __init__ -- a warmstart therefore restarts them at warmup:
    push 0.25 / sustained 0 N / ik 0.6 under a critic that learned values at 1.5 / 50 N / 1.0,
    and the world then steps every 125 iterations. Setting the counter to loaded_iteration x
    num_steps_per_env puts every term at the level the parent finished on. reset() does not
    touch the counter, so setting it once before learn() is enough.
    """
    if args_cli.curriculum_step_offset is None and not args_cli.resume_curriculum:
        return
    loaded_it = int(getattr(runner, "current_learning_iteration", 0))
    nspe = int(agent_cfg.num_steps_per_env)
    offset = int(args_cli.curriculum_step_offset) if args_cli.curriculum_step_offset is not None else loaded_it * nspe
    base = env.unwrapped
    before = int(base.common_step_counter)
    base.common_step_counter = offset
    # Apply NOW, for every env. Curriculum terms are otherwise only re-evaluated when an env
    # resets, so with few envs the warmup-level event params (and the logged Curriculum/*
    # values) would stay stale for many iterations -- the 4-iteration smoke logged push 0.25
    # after the counter was set (2026-09-21). compute(None) evaluates all terms, writes the
    # event-term params (push velocity range etc.) and stores the state that gets logged.
    levels = {}
    cm = getattr(base, "curriculum_manager", None)
    if cm is not None:
        cm.compute(env_ids=None)
        st = getattr(cm, "_curriculum_state", {}) or {}
        for k, v in st.items():
            try:
                levels[k] = float(v.item() if hasattr(v, "item") else v)
            except Exception:
                levels[k] = str(v)
        # extras["log"] (what rsl_rl prints as Curriculum/*) is only rewritten inside _reset_idx,
        # so until some env resets the console shows the wrapper-init values (push 0.25) even
        # though the event params already carry the parent's level -- a 64-env 4-iteration smoke
        # printed exactly that (2026-09-21). Write the recomputed state in so iteration 1 is truthful.
        try:
            log = base.extras.setdefault("log", {})
            for k, v in st.items():
                if isinstance(v, dict):     # a dict state (mdp.adr.adr_gate) = one key per entry, as CurriculumManager.reset logs it:
                    log.update({f"Curriculum/{k}/{kk}": vv for kk, vv in v.items()})   # a dict value crashes rsl_rl's logger
                else:
                    log[f"Curriculum/{k}"] = v
        except Exception as e:  # cosmetic only -- never fail a run over the log line
            print(f"[WARN]: resume_curriculum: could not pre-fill extras['log'] ({e})")
    print(f"[INFO]: resume_curriculum: common_step_counter {before} -> {offset} "
          f"(loaded iteration {loaded_it} x {nspe} steps/iter); curriculum recomputed for all envs -> "
          f"{levels if levels else 'no curriculum manager'}", flush=True)


def _apply_critic_warmup(runner, n_iters: int):
    if not n_iters:
        return
    alg = runner.alg
    if not hasattr(alg, "critic_warmup_updates"):
        raise SystemExit("[ERROR]: --critic_warmup_iters needs GuardedPPO as agent.algorithm.class_name "
                         f"(got {type(alg).__name__}) -- refusing to run a warm-up that would silently not happen")
    alg.critic_warmup_updates = int(n_iters)
    print(f"[INFO]: critic_warmup: actor gradients dropped for the first {n_iters} PPO iterations "
          f"(critic-only; policy net and std frozen). Loss/critic_only logs the phase.", flush=True)


def _reset_noise_std(runner, value: float):
    """Set the actor's exploration std to `value` after a warmstart load.

    rsl_rl's GaussianDistribution (rsl_rl/modules/distribution.py) keeps the std as
    ONE of two nn.Parameters depending on std_type: "scalar" (the default) ->
    `std_param` holds the std itself; "log" -> `log_std_param` holds its log. The
    first version of this helper only knew the log form and silently did nothing on
    the scalar form (p14b smoke, 2026-09-16: "[WARN] no *log_std_param*"). Both are
    handled now; a state-dependent std has neither and is left alone (reported).
    Adam moments for the parameter are kept -- they are gradient statistics, not
    the value.
    """
    import math, torch
    hit = []
    for owner_name in ("actor", "policy", "actor_critic"):
        owner = getattr(runner.alg, owner_name, None)
        if owner is None:
            continue
        for name, prm in owner.named_parameters():
            if name.endswith("log_std_param"):
                before = torch.exp(prm.detach()).mean().item()
                with torch.no_grad():
                    prm.fill_(math.log(value))
            elif name.endswith("std_param"):
                before = prm.detach().mean().item()
                with torch.no_grad():
                    prm.fill_(value)
            else:
                continue
            hit.append((f"{owner_name}.{name}", before))
    if not hit:
        print("[WARN]: --reset_noise_std given but no std_param / log_std_param parameter found "
              "(state-dependent std, or a different distribution) -- nothing changed.")
        return
    for name, before in hit:
        print(f"[INFO]: reset_noise_std: {name} mean std {before:.3f} -> {value:.3f}")


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )
    if args_cli.clip_actions is not None:
        if args_cli.clip_actions <= 0:
            raise SystemExit("[ERROR]: --clip_actions must be > 0: the wrapper clamps to [-c, c], so 0 would zero every action")
        agent_cfg.clip_actions = float(args_cli.clip_actions)     # read by RslRlVecEnvWrapper below, dumped to agent.yaml
        print(f"[INFO]: raw action clip ON: actions clamped to +-{agent_cfg.clip_actions:g} before env.step")

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # multi-gpu training configuration
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        # set seed to have diversity in different threads
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # This way, the Ray Tune workflow can extract experiment name.
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # save resume path before creating a new log_dir
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # create runner from rsl-rl
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    resume_infos, resumed = None, False
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # OBSERVATION HISTORY (2026-12-07): a policy group with history_length > 1 warm-started from a ONE-frame checkpoint gets the
        # parent's actor expanded (newest-frame columns = the parent's, older = 0; utils/history_warmstart.py). Without a history,
        # or when the checkpoint already reads the stacked width, it returns False at once and the load below runs as before.
        from unitree_rl_lab.utils.history_warmstart import maybe_load_with_history
        if maybe_load_with_history(env.unwrapped, runner, resume_path):
            # the history loader read the checkpoint itself and keeps its bool contract: ADR's state rides in the same file's infos
            # (a one-frame ADR parent carries infos['adr'], a non-ADR parent none -> adr_init), so read it here as _safe_resume returns it
            resume_infos = torch.load(resume_path, map_location="cpu", weights_only=False).get("infos")
        else:
            # load previously trained model with fallback for architecture changes
            resume_infos = _safe_resume(runner, resume_path)
        resumed = True
        if args_cli.reinit_critic:
            from unitree_rl_lab.tasks.locomotion.agents.guarded_ppo import reinit_critic
            reinit_critic(runner.alg)
        if args_cli.reset_noise_std is not None:
            _reset_noise_std(runner, float(args_cli.reset_noise_std))
        _apply_curriculum_offset(env, runner, agent_cfg, args_cli)
    elif args_cli.resume_curriculum or args_cli.curriculum_step_offset is not None or args_cli.reinit_critic:
        print("[WARN]: --resume_curriculum / --reinit_critic given without a warmstart (no --resume) -- ignored.")
    _apply_critic_warmup(runner, int(args_cli.critic_warmup_iters))
    # ADR (mdp/adr.py, 2026-12-07): restore its state from the resumed checkpoint's infos (none / a non-ADR parent -> adr_init) and
    # carry it into every checkpoint this run saves. Returns None and changes nothing on an env without ADR.
    from unitree_rl_lab.tasks.locomotion.mdp import adr as adr_mdp
    adr_mdp.attach_to_runner(env.unwrapped, runner, resume_infos, resumed)

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    export_deploy_cfg(env.unwrapped, log_dir)
    # copy the environment configuration file to the log directory
    shutil.copy(
        inspect.getfile(env_cfg.__class__),
        os.path.join(log_dir, "params", os.path.basename(inspect.getfile(env_cfg.__class__))),
    )

    # run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    # 2026-11-10 EXIT WATCHDOG: on the aspired server all four s1_pilot rows saved their last checkpoint and synced wandb at 02:07-02:18,
    # then the Isaac shutdown below hung until 08:36 -- four queue slots and 15 GB of GPU each held for 6 h. Everything worth keeping is
    # on disk once learn() returns, so the shutdown gets EXIT_GRACE_S and then the process leaves hard with exit 0 (the queue runner
    # reaps exit 0 as DONE). A daemon timer: it never keeps a clean exit waiting.
    import threading
    _grace = float(os.environ.get("TRAIN_EXIT_GRACE_S", "300"))
    _wd = threading.Timer(_grace, lambda: (print(f"[train] shutdown still running after {_grace:.0f} s -> os._exit(0)", flush=True), os._exit(0)))
    _wd.daemon = True
    _wd.start()

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
