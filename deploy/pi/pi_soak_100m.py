"""Run isolated Pi benchmark sweeps with whole-run thermal, RAM and time limits."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time


def sample():
    ram = Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]
    temp = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text())
    flags = None
    if shutil.which("vcgencmd"):
        value = subprocess.check_output(["vcgencmd", "get_throttled"], text=True, timeout=3)
        flags = int(value.strip().split("=")[1], 16)
    return dict(time=time.time(), available_mib=int(ram) // 1024, temp_c=temp / 1000, flags=flags)


def safe(row, starting):
    return (0 < row["temp_c"] < 78 and row["available_mib"] >= (450 if starting else 180)
            and not ((row["flags"] or 0) & 15))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--minutes", type=int, default=60)
    parser.add_argument("--sweeps", type=int, default=1)
    args = parser.parse_args()
    if not args.tokenizer.is_file() or min(args.minutes, args.sweeps) < 1:
        parser.error("provide an existing npz and positive limits")
    if not Path("/proc/device-tree/model").read_bytes().startswith(b"Raspberry Pi 3 Model B"):
        parser.error("expected a Raspberry Pi 3 Model B")
    root = Path(tempfile.mkdtemp(prefix="hgai-soak-"))
    print(root, flush=True)
    end = time.monotonic() + 60 * args.minutes
    script = Path(__file__).with_name("pi_bench_100m.sh")
    with (root / "health.jsonl").open("w") as log:
        def monitor(starting):
            row = sample()
            print(json.dumps(row), file=log, flush=True)
            if not safe(row, starting) or time.monotonic() >= end:
                raise SystemExit("Stopped at health or time limit. Inspect health.jsonl")

        for i in range(args.sweeps):
            monitor(True)
            work = root / str(i)
            proc = subprocess.Popen(["bash", str(script), str(args.tokenizer)],
                                    env=dict(os.environ, WORK=str(work)), start_new_session=True)
            try:
                while proc.poll() is None:
                    monitor(False)
                    time.sleep(2)
                monitor(False)
                if proc.returncode or not (work / "results.jsonl").stat().st_size:
                    raise SystemExit("Failed sweep or no measurements")
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait()


if __name__ == "__main__":
    main()
