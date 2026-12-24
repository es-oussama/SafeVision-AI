"""Read-only CPU/RAM sampling for explicitly identified QA process trees.

No browser connection, camera access, neural import, or process mutation. CPU
is calculated from process user+system time deltas, never from a thread setting.
100% in cpu_one_core_percent means one logical CPU; machine-normalized percent
uses all logical CPUs. Summed RSS includes shared pages and is not unique RAM.
Use a fresh output directory and stop the sampler with Ctrl+C or --stop-file.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import statistics
import time


ROOT = Path(__file__).resolve().parents[1]


def cpu_percentages(previous_cpu, current_cpu, elapsed_seconds, logical_cpus):
    """Return (one-core scale, machine-capacity scale), or no valid interval."""
    values = (previous_cpu, current_cpu, elapsed_seconds, logical_cpus)
    if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in values):
        return None, None
    if elapsed_seconds <= 0 or logical_cpus < 1 or current_cpu < previous_cpu:
        return None, None
    one_core = (current_cpu - previous_cpu) * 100 / elapsed_seconds
    return one_core, one_core / logical_cpus


class ProcessTree:
    def __init__(self, pid, psutil_module, logical_cpus):
        self.psutil = psutil_module
        self.root = psutil_module.Process(pid)
        self.root_created = self.root.create_time()
        self.logical_cpus = logical_cpus
        self.previous = {}

    def sample(self, monotonic_seconds):
        psutil = self.psutil
        try:
            # create_time() can be cached on an existing psutil.Process.
            # Reopen the explicit PID before checking for PID reuse.
            current_root = psutil.Process(self.root.pid)
            if current_root.create_time() != self.root_created:
                return {"root_pid": self.root.pid, "available": False, "reason": "root_pid_reused"}
            processes = [current_root, *current_root.children(recursive=True)]
        except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
            return {"root_pid": self.root.pid, "available": False, "reason": type(exc).__name__}
        records, current = [], {}
        unavailable = []
        for process in processes:
            try:
                with process.oneshot():
                    created = process.create_time()
                    times = process.cpu_times()
                    memory = process.memory_info()
                    cpu = float(times.user + times.system)
                    identity = (process.pid, created)
                    previous = self.previous.get(identity)
                    one, normalized = (cpu_percentages(previous[1], cpu,
                        monotonic_seconds - previous[0], self.logical_cpus) if previous else (None, None))
                    records.append({"pid": process.pid, "created_at_seconds": created,
                        "cpu_seconds_user_system": cpu, "cpu_one_core_percent": one,
                        "cpu_machine_capacity_percent": normalized, "rss_bytes": memory.rss,
                        "private_bytes": getattr(memory, "private", None)})
                    current[identity] = (monotonic_seconds, cpu)
            except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
                unavailable.append({"pid": process.pid, "reason": type(exc).__name__})
        complete = (bool(records) and not unavailable and set(current) == set(self.previous)
                    and all(record["cpu_one_core_percent"] is not None for record in records))
        self.previous = current
        return {"root_pid": self.root.pid, "available": bool(records),
            "process_count": len(records), "member_pids": [record["pid"] for record in records],
            "cpu_complete_interval": complete,
            "cpu_one_core_percent": sum(record["cpu_one_core_percent"] for record in records) if complete else None,
            "cpu_machine_capacity_percent": sum(record["cpu_machine_capacity_percent"] for record in records) if complete else None,
            "rss_sum_bytes": sum(record["rss_bytes"] for record in records),
            "private_sum_bytes": (sum(record["private_bytes"] for record in records)
                if records and all(record["private_bytes"] is not None for record in records) else None),
            "unavailable_processes": unavailable, "processes": records}


def describe(values):
    valid = [value for value in values if value is not None]
    return {"valid_samples": len(valid), "minimum": min(valid) if valid else None,
            "median": statistics.median(valid) if valid else None, "maximum": max(valid) if valid else None,
            "first": valid[0] if valid else None, "last": valid[-1] if valid else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-pid", type=int, required=True, help="Explicit Streamlit root PID; includes its children.")
    parser.add_argument("--chrome-pid", type=int, help="Explicit isolated QA Chrome root PID; includes only its children.")
    parser.add_argument("--interval", type=float, default=5.)
    parser.add_argument("--duration", type=float, default=120., help="Seconds; use 1200 for the 20-minute manual run.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path, help="Optional path whose creation ends sampling; never modified here.")
    args = parser.parse_args()
    assert args.server_pid > 0 and (args.chrome_pid is None or args.chrome_pid > 0)
    assert args.server_pid != args.chrome_pid
    assert math.isfinite(args.interval) and 1 <= args.interval <= 30
    assert math.isfinite(args.duration) and 0 < args.duration <= 86400
    destination = args.output.resolve()
    assert destination.is_relative_to(ROOT / "outputs"), "Evidence must stay under repository outputs."
    assert not args.stop_file or not args.stop_file.exists(), "Use an absent stop-file path."
    import psutil
    logical = psutil.cpu_count(logical=True) or 1
    trees = {"server": ProcessTree(args.server_pid, psutil, logical)}
    if args.chrome_pid:
        trees["chrome"] = ProcessTree(args.chrome_pid, psutil, logical)
    destination.mkdir(parents=True, exist_ok=False)
    info = {"status": "running", "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "logical_cpus": logical, "physical_cpus": psutil.cpu_count(logical=False),
        "psutil": psutil.__version__, "requested_interval_seconds": args.interval,
        "requested_duration_seconds": args.duration, "server_pid": args.server_pid, "chrome_pid": args.chrome_pid,
        "definitions": {"cpu_one_core_percent": "100 percent = one logical CPU, calculated from process user+system time deltas",
            "cpu_machine_capacity_percent": "one-core percent divided by the number of logical CPUs",
            "first_or_changed_membership_cpu": "null: no comparable complete interval; not zero consumption",
            "rss_sum_bytes": "sum of resident working sets, including shared pages; not unique allocated RAM",
            "private_sum_bytes": "sum of platform private-allocation counters when exposed; otherwise null",
            "scope": "only explicitly selected process roots and their current descendants; not whole-machine load attribution",
            "claims": "descriptive samples, no proof of thermal cause, memory leak, physical camera accuracy or bounded transport latency"}}
    fields = ["recorded_at_utc", "monotonic_seconds", "elapsed_seconds", "sampling_cost_ms", "host_cpu_percent"]
    for label in trees:
        fields += [label + "_" + key for key in (
            "available", "process_count", "cpu_complete_interval", "cpu_one_core_percent",
            "cpu_machine_capacity_percent", "rss_sum_bytes", "private_sum_bytes")]
    summaries = {label: {key: [] for key in ("cpu_one_core_percent", "cpu_machine_capacity_percent",
                                            "rss_sum_bytes", "private_sum_bytes")} for label in trees}
    started, count, previous_sample = time.perf_counter(), 0, None
    info["start_monotonic_seconds"] = started
    intervals = []
    psutil.cpu_percent(interval=None)  # Establish the host baseline; discard its initial value.
    try:
        with (destination / "samples.jsonl").open("x", encoding="utf-8") as json_stream, \
                (destination / "samples.csv").open("x", encoding="utf-8", newline="") as csv_stream:
            writer = csv.DictWriter(csv_stream, fieldnames=fields)
            writer.writeheader()
            while True:
                now = time.perf_counter()
                if previous_sample is not None:
                    intervals.append(now - previous_sample)
                record = {"recorded_at_utc": datetime.now(timezone.utc).isoformat(), "monotonic_seconds": now,
                          "elapsed_seconds": now - started,
                          "host_cpu_percent": psutil.cpu_percent(interval=None) if count else None}
                flat = dict(record)
                for label, tree in trees.items():
                    group = tree.sample(now)
                    record[label] = group
                    flat.update({label + "_" + key: group.get(key) for key in (
                        "available", "process_count", "cpu_complete_interval", "cpu_one_core_percent",
                        "cpu_machine_capacity_percent", "rss_sum_bytes", "private_sum_bytes")})
                    for key, values in summaries[label].items():
                        values.append(group.get(key))
                record["sampling_cost_ms"] = flat["sampling_cost_ms"] = (time.perf_counter() - now) * 1000
                json_stream.write(json.dumps(record, allow_nan=False) + "\n")
                writer.writerow(flat)
                json_stream.flush()
                csv_stream.flush()
                count += 1
                previous_sample = now
                if time.perf_counter() - started >= args.duration:
                    info["status"] = "complete"
                    break
                if args.stop_file and args.stop_file.exists():
                    info["status"] = "stop_file"
                    break
                time.sleep(max(0., min(args.interval - (time.perf_counter() - now),
                                      args.duration - (time.perf_counter() - started))))
    except KeyboardInterrupt:
        info["status"] = "interrupted"
    except BaseException as exc:
        info.update(status="failed", error=type(exc).__name__ + ": " + str(exc))
        raise
    finally:
        info.update(sample_count=count, actual_elapsed_seconds=time.perf_counter() - started,
                    completed_at_utc=datetime.now(timezone.utc).isoformat(),
                    observed_intervals_seconds=describe(intervals),
                    measurements={label: {key: describe(values) for key, values in group.items()}
                                  for label, group in summaries.items()})
        (destination / "summary.json").write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
    print(destination / "summary.json")


if __name__ == "__main__":
    main()
