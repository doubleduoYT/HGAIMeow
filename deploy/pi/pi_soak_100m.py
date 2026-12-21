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


def service_active(name):
    return subprocess.run(["systemctl", "is-active", "--quiet", name], timeout=5).returncode == 0


def safe(row, starting):
    return (0 < row["temp_c"] < 78 and row["available_mib"] >= (450 if starting else 180)
            and not ((row["flags"] or 0) & 15) and row.get("service_ok", True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path, nargs="?", default=None,
                        help="deployed hgai11_int8.npz (default: found from hgaim.service, read-only)")
    parser.add_argument("--service", default=os.environ.get("HGAIM_SERVICE", "hgaim.service"))
    parser.add_argument("--minutes", type=int, default=60)
    parser.add_argument("--sweeps", type=int, default=1)
    args = parser.parse_args()
    if (args.tokenizer is not None and not args.tokenizer.is_file()) or min(args.minutes, args.sweeps) < 1:
        parser.error("provide an existing npz (or none) and positive limits")
    if not Path("/proc/device-tree/model").read_bytes().startswith(b"Raspberry Pi 3 Model B"):
        parser.error("expected a Raspberry Pi 3 Model B")
    root = Path(tempfile.mkdtemp(prefix="hgai-soak-"))
    print(root, flush=True)
    end = time.monotonic() + 60 * args.minutes
    script = Path(__file__).with_name("pi_bench_100m.sh")
    svc_was_active = service_active(args.service)
    with (root / "health.jsonl").open("w") as log:
        def monitor(starting):
            row = sample()
            row["service_ok"] = (not svc_was_active) or service_active(args.service)
            print(json.dumps(row), file=log, flush=True)
            if not safe(row, starting) or time.monotonic() >= end:
                raise SystemExit("Stopped at health or time limit. Inspect health.jsonl")

        for i in range(args.sweeps):
            monitor(True)
            work = root / str(i)
            argv = ["bash", str(script)] + ([str(args.tokenizer)] if args.tokenizer else [])
            proc = subprocess.Popen(argv, env=dict(os.environ, WORK=str(work), HGAIM_SERVICE=args.service),
                                    start_new_session=True)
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
