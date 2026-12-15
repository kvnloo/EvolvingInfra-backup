"""Capture five consecutive forwards on one real TP4 worker during warmup."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import ProxyHandler, Request, build_opener


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True)
    p.add_argument("--dest", required=True)
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("--delay", type=float, default=150)
    a = p.parse_args()
    client = build_opener(ProxyHandler({}))
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    evidence = {"worker": "w60", "scheduled_ns": time.time_ns(), "delay_s": a.delay}

    def save():
        tmp = a.receipt.with_suffix(".tmp")
        tmp.write_text(json.dumps(evidence, indent=2) + "\n")
        tmp.replace(a.receipt)

    save()
    time.sleep(a.delay)
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        try:
            with client.open(a.url + "/v1/loads?include=core", timeout=2) as resp:
                load, = json.load(resp)["loads"]
            if load["num_running_reqs"] > 0:
                evidence["trigger_load"] = load
                break
        except Exception as exc:
            evidence["last_load_error"] = repr(exc)
        time.sleep(0.5)
    else:
        evidence["error"] = "No live decode batch in the warmup trigger interval"
        save()
        return
    body = dict(output_dir=a.dest, activities=["CPU", "GPU"], start_step=1,
                num_steps=5, with_stack=False, record_shapes=False,
                detailed_annotations=True)
    evidence.update(submitted_ns=time.time_ns(), body=body)
    save()
    try:
        req = Request(a.url + "/start_profile", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
        with client.open(req, timeout=150) as resp:
            evidence.update(status=resp.status, response=resp.read().decode())
    except Exception as exc:
        evidence["error"] = repr(exc)
    evidence["returned_ns"] = time.time_ns()
    save()


if __name__ == "__main__":
    main()
