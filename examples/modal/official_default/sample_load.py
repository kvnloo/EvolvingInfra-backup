"""Take one synchronized, timestamped scheduler-load sample per worker and second."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import time
from urllib.parse import urlsplit


FIELDS = ("timestamp", "dp_rank", "num_running_reqs", "num_waiting_reqs",
          "num_waiting_uncached_tokens", "num_used_tokens", "max_total_num_tokens",
          "num_total_tokens", "num_active_tokens", "token_usage")
SECOND = 1_000_000_000


class Worker:
    def __init__(self, name, spec):
        target = urlsplit(spec["url"])
        self.connection = http.client.HTTPConnection(target.hostname, target.port, timeout=2)
        self.name, self.role = name, spec["role"]

    def sample(self):
        row = dict(worker=self.name, role=self.role, query_ns=time.time_ns())
        try:
            self.connection.request("GET", "/v1/loads?include=core")
            res = self.connection.getresponse()
            data = res.read()
            if res.status != 200:
                raise ValueError(f"HTTP {res.status}: {data[:220]!r}")
            load, = json.loads(data)["loads"]
            for required in ("num_running_reqs", "num_used_tokens", "max_total_num_tokens"):
                if load.get(required) is None:
                    raise KeyError(required)
            row.update({k: load.get(k) for k in FIELDS})
        except Exception as exc:
            self.connection.close()
            row["error"] = repr(exc)
        row["received_ns"] = time.time_ns()
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stop-file", required=True, type=Path)
    # The stop file ends sampling with the replay; the bound only stops an orphaned sampler.
    parser.add_argument("--max-seconds", type=int, default=6 * 3600)
    args = parser.parse_args()
    workers = [Worker(k, v) for k, v in json.loads(args.inventory.read_bytes()).items()]
    assert len(workers) == 16 and any(w.role == "decode" for w in workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    slot = time.time_ns() // SECOND + 1
    last = slot + args.max_seconds
    with ThreadPoolExecutor(len(workers)) as pool, args.output.open("x", buffering=1) as out:
        while slot < last and not args.stop_file.exists():
            time.sleep(max(0, slot - time.time()))
            rows = list(pool.map(lambda w: w.sample(), workers))
            row = {"tick_ns": slot * SECOND, "workers": rows}
            out.write(json.dumps(row, separators=(",", ":")) + "\n")
            slot = max(slot + 1, time.time_ns() // SECOND + 1)


if __name__ == "__main__":
    main()
