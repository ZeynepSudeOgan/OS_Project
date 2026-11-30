# Mini Agent OS — starter kit

A small operating-system kernel in Python whose processes are LLM agents.
The full project brief (requirements, deadlines, grading) is on the course page.

## Your group and what you must implement

Groups have 3 or 4 members. The number of required modules equals your group size:

| Group size | Required modules | Plus |
|---|---|---|
| 3 | M1, M2, M3 | M5 experiments (whole group) |
| 4 | M1, M2, M3, M4 | M5 experiments (whole group) |

The grader reads `team.json` to find your group size, so list **every** member there
(name and student ID). A missing or invalid `team.json` means all four modules are graded.
If a member drops the course, tell the instructor at once.

| Deadline | What | Graded by |
|---|---|---|
| Fri Nov 6 | group registered on Canvas | - |
| Fri Nov 13 | proposal: `team.json` + a 1-page plan | feedback only |
| Fri Nov 27, 23:59 | Milestone 1: `team<NN>.zip` | hidden checkpoint tests of M1 and M2 (4%) |
| Fri Dec 18, 23:59 | Milestone 2: `team<NN>.zip` | all hidden tests of your required modules (6%) |
| Mon Dec 28, 23:59 | Final: code, own tests, `M5_report.pdf`, README | tests, report, demo (15%) |

Milestones may be up to 24 hours late with a 25% penalty. The final submission is not accepted late.

## Setup (week 1)

Python 3.10 or newer. Only the standard library is used; install `pytest` for the tests.

```
python -m pip install pytest
python run.py workloads/01_hello.json
```

Until M1 is implemented, `run.py` stops and tells you which TODO it reached first.
That is expected — it is your starting point.

## What is where

```
agentos/
  llm/            mock LLMs (ScriptedLLM, RuleLLM, FaultyLLM) and an optional Ollama example   GIVEN
  kernel/
    kernel.py     the main loop: dispatch, one step, blocking, termination                 GIVEN
    process.py    the process control block (PCB) and states                               GIVEN
    syscalls.py   validate_call, SyscallTable.dispatch                                     M1
    protection.py capabilities and the file-system sandbox                                 M1
    scheduler.py  round-robin, priority, compute_metrics (FCFS is a worked example)        M2
    memory.py     context eviction (fifo, summarize) and recall                            M3
    ipc.py        mailboxes, locks, wait-for graph, deadlock victim                        M4
  workload.py     loads a workload JSON and builds a kernel                                GIVEN
  trace.py        summary table, Gantt chart, event log                                    GIVEN
run.py            command-line runner                                                      GIVEN
workloads/        small example scenarios, one per module
experiments/      the workloads for your M5 report
tests/public/     a sample of the grading tests
tests/team/       put your own tests here
```

Search for `TODO` to find every function you must write. Each one has a docstring
that defines the exact behaviour the hidden tests check. Anything marked
`# INTERFACE` must keep its name and signature.

## Useful commands

```
python run.py workloads/02_scheduling.json --scheduler rr --quantum 1 --gantt
python run.py workloads/03_protection.json --events
python run.py workloads/04_memory.json --context-tokens 40 --policy summarize --events
python run.py workloads/05_ipc_deadlock.json --gantt --events
python run.py workloads/06_rule_demo.json --events          # goals in plain English (RuleLLM)
python run.py experiments/sched_mix.json --scheduler priority --json out.json
python -m pytest tests/public tests/team
```

In the Gantt chart `#` means running on the LLM, `-` blocked and `.` ready but waiting.

## Experiments (M5)

- `experiments/sched_mix.json`: run with `--scheduler fcfs`, `rr --quantum 1`, `rr --quantum 2`,
  `rr --quantum 4` and `priority`; compare average waiting, response and throughput.
- `experiments/memory_pressure.json`: run with `--context-tokens 40`, `80` and `160`, each with
  `--policy fifo` and `--policy summarize`; compare evictions and page faults.

Use `--json` to save each run and build your tables or charts from those files.

## Optional: a real model

`agentos/llm/ollama_adapter.py` shows how a real model plugs in behind the same interface
(`--llm ollama --model llama3.2:3b`). It earns no points and is never used by the tests.
Never commit API keys.

## Submitting

Zip the whole project folder as `team<NN>.zip`, keeping this layout. Before you submit:

1. `python -m pytest tests/public` passes.
2. `team.json` lists every member (3 or 4 entries, real names and student IDs).
3. `README.md` ends with a short "AI tools used" section.
4. Final only: `M5_report.pdf` is in the top folder and README has a short design section.
