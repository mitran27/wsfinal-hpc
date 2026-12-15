"""Modal runner for the larger LLM decision teachers (the cluster's A100 hours are nearly spent).

    modal run modal/teach.py --model qwen2.5-72b --pools <modal_pools.jsonl> --out <work/teachers> [--limit N]
    modal run modal/teach.py::fetch --model qwen2.5-72b --pools ... --out ...     (if the local session died)

Pool text goes to the container as a function argument only (MS MARCO text; approved by the user 14 Dec 2026 for a
private Modal account). The weights are cached in the private volume `wsfinal-teach`, and so is the result
(probabilities only, no text) so `fetch` can rebuild the outputs. Llama-3.3 is gated: it needs a Modal secret named
`huggingface` holding HF_TOKEN from an account that accepted Meta's licence.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
MODELS = {   # name: (HF id, function)
    "qwen3-8b": ("Qwen/Qwen3-8B", "one"),
    "qwen3-32b": ("Qwen/Qwen3-32B", "one"),
    "qwen2.5-72b": ("Qwen/Qwen2.5-72B-Instruct", "two"),
    "llama3.3-70b": ("meta-llama/Llama-3.3-70B-Instruct", "two_hf"),
}

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.6.0", "transformers==4.51.3", "accelerate==1.6.0", "numpy<2.3", "hf_transfer==0.1.9")
         .env({"HF_HOME": "/cache/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_file(HERE / "teachcore.py", "/root/teachcore.py"))
vol = modal.Volume.from_name("wsfinal-teach", create_if_missing=True)
app = modal.App("wsfinal-teach", image=image)


def _score(model_id: str, records: list[dict], key: str) -> dict:
    sys.path.insert(0, "/root")
    import teachcore
    t0 = time.time()
    t = teachcore.Teacher(model_id)
    vol.commit()                                        # keep the downloaded weights for the next run
    print(f"[{model_id}] loaded in {time.time() - t0:.0f}s", flush=True)
    t1 = time.time()
    probs = teachcore.score_records(t, records, log=lambda m: print(m, flush=True))
    res = {"model": model_id, "probs": probs.tolist(), "keys": [[r["split"], r["qid"]] for r in records],
           "load_seconds": round(t1 - t0, 1), "score_seconds": round(time.time() - t1, 1)}
    Path(f"/cache/out/{key}.json").parent.mkdir(parents=True, exist_ok=True)
    Path(f"/cache/out/{key}.json").write_text(json.dumps(res))
    vol.commit()
    return res


KW = dict(volumes={"/cache": vol}, timeout=3 * 3600)


@app.function(gpu="H100", **KW)
def one(model_id: str, records: list[dict], key: str) -> dict:
    return _score(model_id, records, key)


@app.function(gpu="H100:2", **KW)
def two(model_id: str, records: list[dict], key: str) -> dict:
    return _score(model_id, records, key)


@app.function(gpu="H100:2", secrets=[modal.Secret.from_name("huggingface")], **KW)
def two_hf(model_id: str, records: list[dict], key: str) -> dict:
    return _score(model_id, records, key)


def _records(pools: str, limit: int) -> list[dict]:
    recs = [json.loads(line) for line in open(pools)]
    if limit:                                           # smoke run: the first `limit` pools of every split
        seen = {}
        recs = [r for r in recs if seen.setdefault(r["split"], []).append(1) or len(seen[r["split"]]) <= limit]
    return recs


def _write(model: str, out: str, recs: list[dict], res: dict, limit: int) -> None:
    sys.path.insert(0, str(HERE))
    import numpy as np
    import teachcore
    if [list(k) for k in res["keys"]] != [[r["split"], r["qid"]] for r in recs]:
        raise SystemExit("the saved result does not match these pools")
    name = model + (f"-n{limit}" if limit else "")
    rep = teachcore.write_outputs(Path(out), name, res["model"], recs, np.array(res["probs"], np.float32),
                                  {"pools_per_second": round(len(recs) / max(res["score_seconds"], 1e-9), 3),
                                   "load_seconds": res["load_seconds"], "score_seconds": res["score_seconds"],
                                   "runner": "modal"})
    print(json.dumps(rep, indent=2))
    print(f"-> {Path(out) / name}")


@app.local_entrypoint()
def main(model: str, pools: str, out: str, limit: int = 0):
    model_id, fn = MODELS[model]
    recs = _records(pools, limit)
    print(f"{model} ({model_id}): {len(recs)} pools, " + ", ".join(
        f"{s} {sum(r['split'] == s for r in recs)}" for s in dict.fromkeys(r['split'] for r in recs)))
    res = {"one": one, "two": two, "two_hf": two_hf}[fn].remote(model_id, recs, f"{model}-n{limit}")
    _write(model, out, recs, res, limit)


@app.local_entrypoint()
def fetch(model: str, pools: str, out: str, limit: int = 0):
    raw = b"".join(vol.read_file(f"out/{model}-n{limit}.json"))
    _write(model, out, _records(pools, limit), json.loads(raw), limit)
