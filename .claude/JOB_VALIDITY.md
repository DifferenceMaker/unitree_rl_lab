# Job validity checklist (queue runs: scripts/queue/<wave>/*.job in aspired-isaac-lab)

Operator 2026-10-22: "I am sort of sick of reminding what needs to be checked for a run to be valid." Every item below is done, in order,
for every authored job before it is called valid; a hook (`.claude/hooks/job_validity.py`) injects this file whenever a .job is
written and the enqueue gate whenever a command copies into `queue/pending/`. Report the result of each item; a skipped item is
reported as skipped, never as passed.

## A. Authoring (the job file + the code)
1. TASK matches the lineage: the parent milestone's `params/env.yaml` is the ground truth (jobs may omit TASK=; the p13 Balance-Q accident).
2. WARMSTART names an existing milestone in `aspired-isaac-lab/milestone_checkpoints/` with the intended `model_N.pt`; scratch rows have none.
3. The parent's genes are re-applied in the job (a warmstart row = the parent's gene chain + exactly its lever).
4. TRAIN_ARGS = the line's procedure (walk: `--resume_curriculum --critic_warmup_iters 300 agent.algorithm.use_clipped_value_loss=false`; balance/desk: its FIXLR trunk); ITERATIONS / NUM_ENVS / SEED as the wave states.
5. Body = the line's URDF (`h1_2_comx06_hand790.urdf` unless the row says otherwise); SYM vs stock comes from ROBOT_ASSETS_DIR, not the filename.
6. Bible pre-flight on every new or changed reward term (`notes/RL_BIBLE.md`): gate only on observable state, kernel not flat where the robot lives, income vs wall stated, income deltas on a warmstart flagged (detonation risk).
6b. TESTABLE LEVER (operator 2026-11-09): name the exam metric or constraint that measures what this row's lever is FOR (the thing
    we want on the robot); if the exam cannot see it, add the measurement to the exam first (new version + recalibration) or write the
    blind spot into the HYPOTHESIS. A lever the exam cannot see silently passes (encoder DR in a perfect-encoder sim, arm swing without
    an arm-sway metric) and an Optuna study drives its cost to zero.
7. Guards present for the line: the runner's `class_name` is GuardedPPO in the resolved agent.yaml.
8. Observation or critic width changed -> a padded transplant milestone (`lm7e/pad_critic.py`), never a strict load of the old checkpoint; the mirror map knows every new obs term.
9. HYPOTHESIS.md for the wave: rows, deltas vs the named parent, what each tests, numeric criteria, read order.
9b. A WRITTEN HYPOTHESIS PER RUN (operator 2026-10-29): the .job header comment states what the row tests and what a yes/no looks like, and
    the wave HYPOTHESIS.md has the row's line; at harvest `harvest_done.sh` writes it into the milestone as HYPOTHESIS.md (fleetdeck's policy
    page shows it above the conclusions). A row without one is not valid (lm7g_airtime_clear9 reached fleetdeck with an empty hypothesis).

## B. Smoke and proof
10. Local smoke through the real queue path: `scripts/queue/smoke_jobs.sh` (always `--no-wandb`), PASS = reached the last iteration.
11. First iteration == the parent's N (warmstart) or 0 (scratch), and `Loading model checkpoint ... <parent>` names the right milestone.
12. Lineage check on the smoke run (`lineage_check_<wave>.py`): the env.yaml diff vs the parent milestone's == exactly the lever's keys; lever VALUES as stated; staged checkpoint byte-identical; curriculum resumed; agent.yaml lr / schedule / clip as the procedure. Scratch rows: a validity check of the ledger against the source.
13. 90-iteration liveness smoke (`ITERS=90 ENVS=256`) for every row that adds a term: each new term logs non-zero (Bible item 9).
14. Code committed on LOCAL `aspired/training` (THE training branch; a commit authored elsewhere is cherry-picked onto it locally) and PUSHED; the training host (H200 pod / aspired server) only `git pull`s it, clean fast-forward; the touched files parse there; the host's code has the genes. NEVER commit on a server (operator 2026-10-23: servers read, only the workstation writes and pushes; the pre-10-23 "cherry-pick on the pod" rule left 16 commits pod-only for two weeks). `aspired/fastsac` is RETIRED (tag `archive/aspired/fastsac`).
15. Jobs (and any transplant milestone) pulled on the training host; job md5 host == local.
16. Smoke on the training host through the same harness with the MPS pipe exported: PASS (H200: smoke_jobs.sh; aspired server: a `queue_smoke` runner from `~/work_toms/env.sh`, which also proves the GPU pin).

## C. Enqueue gate
17. The operator's explicit word for these runs (an approved idea is not consent).
18. Runner alive; `CUDA_MPS_PIPE_DIRECTORY` in its environment; queue state recorded (running / pending / done).
19. No `logs/milestones/<name>` shadowing the warmstart milestone on the training host (rsl_rl loads the newest checkpoint there).
20. Copy into `queue/pending/` one file at a time (FIFO by mtime), then record ENQUEUED (time UTC, order, queue state) in HYPOTHESIS.md, memory and the session log.

## D. Harvest
21. Conda env `isaacsim` active (harvest_done.sh calls a bare `python` for the ONNX export).
22. Pick = the latest clean ±100-it window (`/tmp/validwins.py`), never the "+200 best reward" curriculum reset; checkpoints exist every 25 it, so the pick is a multiple of 25 from the first iteration.
23. C4 `dof_pos_limits >= -0.10` rejects stop-riders whatever they track; `--task` = the line's log dir; `exported/policy.onnx` present in every milestone before the commit.
