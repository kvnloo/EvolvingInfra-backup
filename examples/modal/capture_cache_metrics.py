"""Record per-worker HiCache measurements just before and after the robot replay."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
from urllib.request import ProxyHandler, build_opener


def capture(worker):
    name, url = worker["name"], worker["url"]
    client = build_opener(ProxyHandler({}))
    for attempt in range(3):
        try:
            with client.open(url + "/metrics", timeout=25) as response:
                metrics = response.read()
            with client.open(url + "/server_info", timeout=25) as response:
                settings = json.load(response)
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2)
    (destination / f"{name}.prom").write_bytes(metrics)
    fields = ("enable_hierarchical_cache", "enable_kv_session_retention", "hicache_write_policy",
              "hicache_size", "tp_size", "speculative_num_draft_tokens", "speculative_draft_model_path",
              "disaggregation_mode")
    recorded = {key: settings.get(key) for key in fields}
    (destination / f"{name}.json").write_text(json.dumps(recorded, indent=2))
    return name, recorded


if __name__ == "__main__":
    phase, stage = Path(sys.argv[1]), sys.argv[2]
    destination = phase / "cache-metrics" / stage
    destination.mkdir(exist_ok=True, parents=True)
    workers = json.loads((phase / "planner/controller.json").read_text())["workers"]
    with ThreadPoolExecutor(max_workers=8) as executor:
        snapshots = dict(executor.map(capture, workers))
    print(f"Recorded {len(snapshots)} workers at {stage}", flush=True)
