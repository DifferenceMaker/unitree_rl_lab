# Study validity checklist (Optuna studies: aspired-isaac-lab/scripts/study, `study.py`)

Decision 2026-11-30: a study is checked like a job, before it starts. Every item below is done and reported, in order, before the
first `study.py enqueue`, `study.py autopilot <name> on` or the watcher service. A skipped item is reported as skipped, never as passed.
The jobs a study generates still pass the job checklist (`JOB_VALIDITY.md` A-C); this file adds what only a study has: several hosts,
many trials, nobody between them. The hook `.claude/hooks/job_validity.py` injects section A when a `space_*.yaml` is written and the
whole file before a `study.py create | enqueue | autopilot .. on | watch` command.

## A. Design (`space_<name>.yaml` + `<NAME>_DESIGN.md`)
1. Objective = the exam score (decision 2026-11-30): `exam.version`, `exam.score_version` and the exam world (plant file + md5) pinned in
   the space. The pinned plant file is never overwritten while the study runs; a new fit goes to a NEW file.
2. Anchor: the parent's exam record in exactly that exam version, scorer and world, complete, its score in the space (`anchor`).
3. Noise stated: the parent recipe's seed spread (mean +- sd over >= 5 seeds) and the margin that counts as better
   (s7: 54.5 +- 3.6 over 9 seeds; better = more than ~5 above the centre replicas).
4. Every lever testable (JOB 6b): it names the exam row it acts on; range, scale (log for orders of magnitude) and centre (= the
   parent's value) written down; the lineage check knows its group.
5. What must not get worse is a constraint or inside J (no recorded-not-scored); floors from the parent recipe's seeds; arm hits = 0.
6. Seeded trials, `n_startup`, replicas and seeds per trial written in the space and listed in the design doc.
7. `test_<name>_study.py` PASS on the committed code (space parses, jobs generate, genes resolve, the anchor tells).

## B. Code and parent on every host the autopilot may fill
8. Code committed and pushed locally (unitree_rl_lab `aspired/training`, aspired-isaac-lab `main`); each host `git pull --ff-only` clean,
   HEAD == local; the study's genes import there.
9. PARENT CHECKPOINT ON EVERY HOST (2026-11-30: s6_seed_cover had been trained on the server, the VM never had it, so every VM trial
   would have failed at start; copied to both hosts before the launch): the warmstart milestone the generated jobs name exists on EACH
   host, and the md5 of its `model_N.pt` equals the local copy (s7: aa8a6f55ac76 on local, VM and server).
10. No `logs/milestones/<name>` shadowing the parent on any host (JOB 19).
11. One generated trial job smoked on each host through its runner (JOB 10-16): first iteration == the parent's N, and
    `Loading model checkpoint` names the parent.
12. Disk: free space on each host for the study's run dirs plus headroom (`df -h`; the server's system disk is the tight one, ~80 %).

## C. Runners
13. EVERY HOST RUNS ITS QUEUE RUNNER WITH MPS ON (decision 2026-11-30: "All machines carry a queuer with mps on"): our MPS control
    daemon up on the host's private pipe, and `CUDA_MPS_PIPE_DIRECTORY` non-empty in the runner's own environment
    (`/proc/<runner pid>/environ`). After a reboot a runner may come back time-slicing: restart it with MPS while no job of ours is
    running (server: `scripts/server/start_runner.sh` or its exact command; jobs alive in their own tmux sessions are re-adopted).
    Known risk kept in view: on 2026-10-26 our MPS server on the aspired server exited and took four runs with it.
14. Runner `--max-parallel` == hosts.yaml `max_slots`; GPU count checked (`nvidia-smi -L`); `sec_per_it` measured at that occupancy.
15. Every host reachable by its ssh alias for the whole study (VPN up); fleetdeck optional, never required.

## D. Schedule
16. DEADLINE STATED: `autopilot --deadline <ISO local time>`, or "no deadline" written in the launch record; `--max-trials` likewise.
17. WORKING HOURS: the aspired server is free 08:00-17:00 on work days (decision 2026-11-30). hosts.yaml `enqueue_window` (18:00-22:30,
    decision 2026-11-10) and `must_finish_by` (08:00) cover it, and the estimated training (iterations x measured s/it + export) ends
    before 08:00. No `--all-hours server` unless said for this study; a daytime start only on an explicit word for that run.
18. Exam capacity on the workstation: rigs free (other rig users yield to exams), RAM > 8 GB, /dev/shm not full, the exam watchdog on.

## E. Launch gate
19. The explicit green light for THIS study, recorded with its words and time (the autopilot runs on it; a new study, a re-space or a
    new host needs a new word).
20. Watcher as a systemd user service: `systemd-run --user --unit study_watch_<name> --setenv=PATH="$PATH" ... study.py watch <name>
    --interval 300`. The PATH matters (2026-12-01): a user service gets a bare PATH whose `python3` is /usr/bin/python3 without numpy,
    so every plant exam the watcher starts dies at `balance_exam_plant.py` (s7 trial 9, 00:10) although the same exam passes from a
    shell. Check: `tr '\0' '\n' < /proc/<watcher pid>/environ | grep ^PATH` names the python the anchor exam ran with. From then
    on nothing is committed, staged, stashed or switched in the aspired-isaac-lab main checkout (the watcher pushes it every pass).
21. ENQUEUED recorded: time, trial -> host, queue state, in the design doc (after the watcher stops if it cannot be committed),
    memory and the session log.
22. First pass read back: per host the running count as planned, each run's log names the parent checkpoint and its first iteration,
    and `studies/<name>/autopilot.json` shows the expected decision per host (server outside its window: "closed").
