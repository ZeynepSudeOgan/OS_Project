"""Text output for a finished run: summary, Gantt chart, event log (GIVEN)."""

LEGEND = "#  running on the LLM    -  blocked    .  ready (waiting)"
QUIET_EVENTS = {"SYSCALL", "ANSWER", "ARRIVE", "SPAWN"}


def summary(report: dict) -> str:
    rows = [("pid", "agent", "exit", "steps", "denied", "evict", "faults", "turn ms", "wait ms", "resp ms")]
    per = (report.get("metrics") or {}).get("per_agent", {})
    for a in report["agents"]:
        m = per.get(a["name"], {})
        rows.append((a["pid"], a["name"], a["exit_reason"], a["steps"], a["denied"], a["evictions"],
                     a["page_faults"], m.get("turnaround_ms", "-"), m.get("waiting_ms", "-"),
                     m.get("response_ms", "-")))
    widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(str(v).ljust(w) for v, w in zip(r, widths)) for r in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    out = "\n".join(lines)
    m = report.get("metrics")
    if m:
        out += (f"\n\nscheduler={report['scheduler']}  makespan={m['makespan_ms']} ms  "
                f"avg turnaround={m['avg_turnaround_ms']:.1f}  avg waiting={m['avg_waiting_ms']:.1f}  "
                f"avg response={m['avg_response_ms']:.1f}  throughput={m['throughput_per_s']:.3f}/s")
    else:
        out += "\n\n(metrics not available: implement compute_metrics in M2)"
    return out


def gantt(report: dict, width: int = 64) -> str:
    end = max(report["end_ms"], 1)
    col = lambda t: min(width - 1, int(t * width / end))
    names = {a["pid"]: a["name"] for a in report["agents"]}
    label_w = max(len(n) for n in names.values()) if names else 5
    rows = {pid: [" "] * width for pid in names}
    for a in report["agents"]:
        if a["arrival_ms"] is not None and a["finish_ms"] is not None:
            for c in range(col(a["arrival_ms"]), col(a["finish_ms"]) + 1):
                rows[a["pid"]][c] = "."
    for pid, s, e in report.get("blocked_segments", []):
        for c in range(col(s), max(col(s), col(e) - 1) + 1):
            rows[pid][c] = "-"
    for pid, s, e in report["timeline"]:
        if e <= s:
            continue
        for c in range(col(s), max(col(s), col(e) - 1) + 1):
            rows[pid][c] = "#"
    axis = f"{'0 ms'.ljust(width - len(str(end)) - 3)}{end} ms"
    lines = [" " * (label_w + 2) + axis]
    for pid in sorted(rows):
        lines.append(f"{names[pid].rjust(label_w)} |{''.join(rows[pid])}|")
    lines.append(" " * (label_w + 2) + LEGEND)
    return "\n".join(lines)


def event_log(report: dict, verbose: bool = False) -> str:
    lines = []
    for e in report["events"]:
        if not verbose and e["event"] in QUIET_EVENTS:
            continue
        extra = {k: v for k, v in e.items() if k not in ("t", "event", "pid", "agent")}
        detail = " ".join(f"{k}={v}" for k, v in extra.items())
        lines.append(f"{e['t']:>7} ms  {e['event']:<10} {e.get('agent', ''):<10} {detail}")
    return "\n".join(lines)
