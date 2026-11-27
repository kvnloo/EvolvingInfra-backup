"""Select the paired LIBERO requests and verify the model and paths seen by the workers."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys


def select_requests(source, dest):
    by_episode = defaultdict(list)
    for line in source.open():
        item = json.loads(line)
        if item["max_new_tokens"] >= 1024:
            by_episode[item["episode"]].append(item)
    for rows in by_episode.values():
        rows.sort(key=lambda entry: hashlib.sha256(entry["id"].encode()).digest())
    selected = []
    for index in range(max(map(len, by_episode.values()))):
        selected.extend(rows[index] for _, rows in sorted(by_episode.items()) if index < len(rows))
        if len(selected) >= 96:
            break
    selected = selected[:96]
    assert len({item["id"] for item in selected}) == 96
    assert len({item["episode"] for item in selected}) == 31
    dest.write_text("".join(json.dumps(item) + "\n" for item in selected))
    print("96 requests across 31 episodes", hashlib.sha256(dest.read_bytes()).hexdigest())


def dispatch():
    result = {}
    for name in ("gdn", "copy"):
        rows = [json.loads(p.read_text()) for p in sorted(Path("dispatch").glob(name + "-*.json"))]
        assert sorted(x["tp_rank"] for x in rows) == list(range(4)), rows
        result[name] = rows
    for row in result["gdn"]:
        mode = "a" if Path.cwd().name == "GdnA" else "b"
        assert row["tree_backend"] and row["mode"] == mode and (mode == "a" or row["packed_rows"]), row
        expected = 0.5
        assert row["blend"] == expected, row
    assert all(x["pinned_nonblocking"] and not x["default_copy"] for x in result["copy"]), result["copy"]
    marker = "DFlash draft vocabulary head:"
    result["head"] = [line.strip() for line in Path("w01.log").open(errors="replace") if marker in line]
    assert any("98304 of 248320 ids, 24576 rows per rank (bfloat16)" in line.lower()
               for line in result["head"]), result["head"]
    Path("dispatch.json").write_text(json.dumps(result, indent=2) + "\n")
    print("GDN B and asynchronous multimodal copy on four ranks", result["gdn"][0]["table_sha256"], result["head"])


if __name__ == "__main__":
    if sys.argv[1] == "select":
        select_requests(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        dispatch()
