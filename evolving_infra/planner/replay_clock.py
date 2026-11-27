"""Use exactly the first client event used by benchmarks/replay/score.py."""
import json
from pathlib import Path


def replay_origin(directory, process_count):
    firsts = []
    for index in range(process_count):
        path = Path(directory) / f"trie-lifecycle-{index}.jsonl"
        try:
            with path.open("rb") as stream:
                line = stream.readline()
        except FileNotFoundError:
            return None
        if not line.endswith(b"\n"):
            return None
        event = json.loads(line)
        firsts.append((event["ts_ns"], event["mono_ns"], index))
    wall, mono, process = min(firsts)
    return dict(ts_ns=wall, mono_ns=mono, process=process, processes=process_count)
