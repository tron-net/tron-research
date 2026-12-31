"""Outer watchdog, loaded before torch. Preserve this directory across billed retries."""
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

OUT = Path("runs/slate-v4/tron-r19-l4")


def allowance(used, spent, rate):
    if not all(math.isfinite(v) and v >= 0 for v in (used, spent, rate)) or rate == 0:
        raise ValueError("invalid billing inputs")
    # Begin shutdown by 110 min or ten seconds before the monetary ceiling.
    return math.floor(min(6600-used, (5-spent)*3600/rate)-10)


def main():
    if sys.argv[1:] not in ([], ["--resume"]):
        raise SystemExit("only --resume is supported")
    OUT.mkdir(parents=True, exist_ok=True)
    ledger = OUT/"budget.json"
    with (OUT/"budget.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        now = time.time()
        start = time.monotonic()
        rate = float(os.getenv("R19_USD_PER_HOUR", "2.50"))
        if not ledger.exists() and (OUT/"manifest.json").exists():
            raise SystemExit("missing cumulative budget ledger")
        state = json.loads(ledger.read_text()) if ledger.exists() else dict(seconds=0, usd=0)
        if "started" in state:
            # Interrupted supervisor. Charge through the present, including downtime.
            elapsed = math.ceil(now-state["started"])
            if elapsed < 0:
                raise SystemExit("clock moved backwards")
            state["seconds"] += elapsed
            state["usd"] += elapsed*state["rate"]/3600
        extra = float(os.getenv("R19_EXTRA_USD", "0"))
        prior = float(os.getenv("R19_EXTRA_SECONDS", "0"))
        if min(extra, prior) < 0:
            raise SystemExit("negative prior cost")
        used, spent = state["seconds"]+prior, state["usd"]+extra+prior*rate/3600
        limit = allowance(used, spent, rate)
        if limit <= 0:
            raise SystemExit("cumulative Round 19 budget exhausted")

        def save(**data):
            tmp = ledger.with_suffix(".tmp")
            tmp.write_text(json.dumps(data))
            tmp.replace(ledger)
            with (OUT/"billing.jsonl").open("a") as stream:
                stream.write(json.dumps(data)+"\n")

        save(seconds=used, usd=spent, started=now, rate=rate, limit=limit)
        cmd = ["timeout", "--kill-after=5s", f"{limit}s", sys.executable, "-u", "-m",
               "bench3.round19", "--device", "cuda", "--out", str(OUT), "--resume"]
        code = subprocess.call(cmd, pass_fds=(lock.fileno(),))
        elapsed = math.ceil(time.monotonic()-start)
        save(seconds=used+elapsed, usd=spent+rate*elapsed/3600, exit=code)
        raise SystemExit(code)


if __name__ == "__main__":
    main()
