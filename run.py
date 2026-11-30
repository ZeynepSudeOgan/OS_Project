"""Run a workload on Mini Agent OS.

    python run.py workloads/01_hello.json
    python run.py workloads/02_scheduling.json --scheduler rr --quantum 1 --gantt
    python run.py workloads/05_ipc_deadlock.json --gantt --events
    python run.py experiments/sched_mix.json --scheduler priority --json out.json
"""

import argparse
import json
import sys

from agentos.trace import summary, gantt, event_log
from agentos.workload import load_workload, build_kernel


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run a Mini Agent OS workload.")
    ap.add_argument("workload")
    ap.add_argument("--scheduler", choices=["fcfs", "rr", "priority"])
    ap.add_argument("--quantum", type=int)
    ap.add_argument("--context-tokens", type=int)
    ap.add_argument("--policy", choices=["fifo", "summarize"])
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--llm", choices=["scripted", "rule", "faulty", "ollama"])
    ap.add_argument("--model", help="model name for --llm ollama")
    ap.add_argument("--sandbox", help="sandbox folder (default: a new temporary folder)")
    ap.add_argument("--gantt", action="store_true", help="print the Gantt chart")
    ap.add_argument("--events", action="store_true", help="print the event log")
    ap.add_argument("--verbose", action="store_true", help="include every event in the log")
    ap.add_argument("--json", help="write the full report to this file")
    args = ap.parse_args(argv)

    wl = load_workload(args.workload)
    try:
        kernel = build_kernel(
            wl, sandbox_root=args.sandbox,
            kernel_overrides={"scheduler": args.scheduler, "quantum": args.quantum,
                              "context_tokens": args.context_tokens, "context_policy": args.policy,
                              "max_steps": args.max_steps},
            llm_overrides={"seed": args.seed, "type": args.llm, "model": args.model})
        report = kernel.run()
    except NotImplementedError as e:
        print(f"Not implemented yet -> {e}", file=sys.stderr)
        print("Implement that TODO first, then run again.", file=sys.stderr)
        return 2

    print(f"workload: {wl.get('name', args.workload)}   sandbox: {kernel.root}\n")
    print(summary(report))
    if args.gantt:
        print("\n" + gantt(report))
    if args.events or args.verbose:
        print("\n" + event_log(report, verbose=args.verbose))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"\nreport written to {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
