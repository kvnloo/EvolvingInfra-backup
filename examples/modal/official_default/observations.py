"""Start the two warmup observers, then seal their files after replay."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import subprocess
import sys
from urllib.request import ProxyHandler, build_opener

SCRIPTS = Path("/opt/pear-dev/examples/modal/official_default")


def start(root, decodes=5, profile_delay=150.0):
    p = root / "robot"
    argv = shlex.split((p / "router.cmd").read_text())
    roles = json.loads((p / "fixed-roles-before.json").read_text())["roles"]
    weights = Path("/weights")
    draft = json.loads((weights / "Qwen3.8-27B-PEAR-DFlash2/config.json").read_bytes())
    revision = json.loads((weights / "Qwen3.8-27B-PEAR-DFlash2.REVISION.json").read_bytes())
    generation = json.loads((weights/"Qwen3.8-27B-PEAR/generation_config.json").read_bytes())
    assert revision["revision"] == "25ecb81d5f895f0787e3d4c4cda836e064a2867f"
    assert (draft["dtype"], draft["dflash_config"]["block_size"]) == ("bfloat16", 8)
    assert (generation["temperature"],generation["top_p"],generation["top_k"]) == (1,.95,20)
    entries = json.loads(argv[argv.index("--kv-worker-map") + 1])
    inventory = {}
    for entry in entries:
        index = entry["id"] - 20001
        node, slot = divmod(index, 2)
        url = entry["url"]
        inventory[f"w{node}{slot}"] = dict(role=roles[url], url=url)
    assert len(inventory) == 16 and sum(w["role"]=="decode" for w in inventory.values()) == decodes
    def read_server(item):
        name, w = item
        with build_opener(ProxyHandler({})).open(w["url"]+"/server_info", timeout=20) as resp:
            cfg = json.load(resp)
        fields = ["model_path","speculative_algorithm","speculative_draft_model_path",
                  "speculative_num_draft_tokens","tp_size","disaggregation_mode","dtype",
                  "kv_cache_dtype","speculative_draft_quantization","enable_peer_kv_servicer",
                  "disaggregation_transfer_backend","enable_kv_session_retention",
                  "hicache_storage_backend","enable_hierarchical_cache","hicache_size","hicache_write_policy"]
        values = {k:cfg.get(k) for k in fields}
        # Verify width 8 is the official setting; 12 and 16 are the width-study arms (recorded per
        # worker in official-settings.json).
        assert (values["tp_size"],values["disaggregation_mode"],values["speculative_algorithm"]) == (4,"symmetric","DFLASH"), (name,values)
        assert values["speculative_num_draft_tokens"] in (8,12,16), (name,values)
        assert values["speculative_draft_model_path"] == "/weights/Qwen3.8-27B-PEAR-DFlash2"
        assert all(values[k] for k in ["enable_peer_kv_servicer","enable_kv_session_retention","enable_hierarchical_cache"])
        # Host cache 62 GB per rank is the official setting; a larger prefill host cache is the
        # P host-size study arm (recorded per worker in official-settings.json).
        assert values["hicache_size"] == 62 or (w["role"] == "prefill" and values["hicache_size"] > 62), (name, values)
        assert (values["hicache_write_policy"], values["disaggregation_transfer_backend"]) == ("write_through","mooncake")
        return name, values
    with ThreadPoolExecutor(8) as pool:
        servers=dict(pool.map(read_server,inventory.items()))
    (p/"official-settings.json").write_text(json.dumps(dict(model_revision=revision["revision"],
        draft=draft["dflash_config"],generation=generation,workers=servers),indent=2))
    invfile = p/"observed-workers.json"
    invfile.write_text(json.dumps(inventory,indent=2))
    programs = [
        ("sample_load.py", ["--inventory",str(invfile),"--output",str(p/"worker-loads.jsonl"),
                            "--stop-file",str(p/"worker-loads.stop")]),
        ("profile_batch.py", ["--url",inventory["w60"]["url"],"--dest",str(p/"spec-timeline"),
                              "--receipt",str(p/"timeline-request.json"),"--delay",str(profile_delay)]),
    ]
    for script, args in programs:
        with (p/(script+".log")).open("wb") as f:
            subprocess.Popen([sys.executable,str(SCRIPTS/script),*args],stdout=f,stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL,start_new_session=True,close_fds=True)


if __name__=="__main__":
    root = Path(sys.argv[2])
    if sys.argv[1]=="start":
        # argv[4]: seconds after observer start of the one 5-forward profile of w60 (default 150, warmup)
        start(root, int(sys.argv[3]) if len(sys.argv) > 3 else 5, float(sys.argv[4]) if len(sys.argv) > 4 else 150.0)
    elif sys.argv[1]=="stop":
        (root/"robot/worker-loads.stop").touch()
