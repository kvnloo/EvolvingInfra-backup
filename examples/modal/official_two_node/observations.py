"""Start the two warmup observers, then seal their files after replay."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import subprocess
import sys
from urllib.request import ProxyHandler, build_opener

SCRIPTS = Path("/opt/pear-dev/examples/modal/official_two_node")


def start(root):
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
    assert set(inventory) == {"w00","w10"} and inventory["w00"]["role"]=="prefill" and inventory["w10"]["role"]=="decode"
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
        assert (values["tp_size"],values["disaggregation_mode"],values["speculative_algorithm"],
                values["speculative_num_draft_tokens"]) == (4,"symmetric","DFLASH",8), (name,values)
        assert values["speculative_draft_model_path"] == "/weights/Qwen3.8-27B-PEAR-DFlash2"
        assert all(values[k] for k in ["enable_peer_kv_servicer","enable_kv_session_retention","enable_hierarchical_cache"])
        assert (values["hicache_size"], values["hicache_write_policy"], values["disaggregation_transfer_backend"]) == (62,"write_through","mooncake")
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
        ("profile_batch.py", ["--url",inventory["w10"]["url"],"--dest",str(p/"spec-timeline"),
                              "--receipt",str(p/"timeline-request.json"),"--delay","150"]),
    ]
    for script, args in programs:
        with (p/(script+".log")).open("wb") as f:
            subprocess.Popen([sys.executable,str(SCRIPTS/script),*args],stdout=f,stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL,start_new_session=True,close_fds=True)


if __name__=="__main__":
    root = Path(sys.argv[2])
    if sys.argv[1]=="start":
        start(root)
    elif sys.argv[1]=="stop":
        (root/"robot/worker-loads.stop").touch()
