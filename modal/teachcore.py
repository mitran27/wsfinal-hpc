"""LLM decision teacher, model-agnostic: the same pools, prompt and read-out as rerank.q.llmteach (Qwen3-14B on the
cluster), for any chat model. The model reads one pool and answers "how many of these passages answer the query?";
only the next-token distribution over the digits 0-9 is kept (9 = nine or more). Pool-level only: decision behaviour
(how many, answer or abstain), never relevance or order.

Used inside the Modal container (teach.py) and by `write_outputs` on the cluster side; no rerank import needed.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

PASSAGE_TOKENS = 200
PROMPT_VERSION = 1
QUESTION = ("How many of the passages above contain an answer to the query? "
            "Reply with a single digit from 0 to 9 (9 means nine or more).")


class Teacher:
    def __init__(self, model_id: str, device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        cuda = torch.cuda.is_available() and device != "cpu"
        kw = {"device_map": "auto", "dtype": torch.bfloat16} if cuda else {"dtype": torch.float32}
        self.model = AutoModelForCausalLM.from_pretrained(model_id, attn_implementation="sdpa", **kw).eval()
        self.device = next(self.model.parameters()).device
        self.digits = [self.tok.convert_tokens_to_ids(str(k)) for k in range(10)]
        if len(set(self.digits)) != 10 or None in self.digits or self.tok.unk_token_id in self.digits:
            raise ValueError(f"digit tokens are not single tokens: {self.digits}")

    def prompt(self, query: str, passages: list[str]) -> list[int]:
        body = []
        for k, p in enumerate(passages, 1):
            ids = self.tok.encode(p, add_special_tokens=False)[:PASSAGE_TOKENS]
            body.append(f"[{k}] {self.tok.decode(ids)}")
        user = f"Query: {query}\n\nPassages:\n" + "\n".join(body) + f"\n\n{QUESTION}"
        # enable_thinking=False gives Qwen3 the empty think block (as on the cluster); other templates ignore it
        text = self.tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True,
                                            enable_thinking=False, tokenize=False)
        return self.tok.encode(text, add_special_tokens=False)          # the template already has the BOS if any

    def score(self, prompts: list[list[int]]) -> np.ndarray:
        torch = self.torch
        width = max(map(len, prompts))
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        ids = torch.tensor([[pad] * (width - len(p)) + p for p in prompts], device=self.device)
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=self.device)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        with torch.inference_mode():
            logits = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=1).logits[:, -1]
        return torch.softmax(logits[:, self.digits].float(), -1).cpu().numpy()


def score_records(t: Teacher, records: list[dict], batch_tokens: int = 24000, log=print) -> np.ndarray:
    """probs [len(records), 10] in record order; batches of similar length, halved on out-of-memory."""
    prompts = [t.prompt(r["query"], r["passages"]) for r in records]
    order = sorted(range(len(records)), key=lambda i: len(prompts[i]))
    probs = np.full((len(records), 10), np.nan, np.float32)
    start, b = time.time(), 0
    while b < len(order):
        n = 1
        while b + n < len(order) and len(prompts[order[b + n]]) * (n + 1) <= batch_tokens:
            n += 1
        idx = order[b:b + n]
        try:
            probs[idx] = t.score([prompts[i] for i in idx])
        except t.torch.cuda.OutOfMemoryError:
            t.torch.cuda.empty_cache()
            if n == 1:
                raise
            batch_tokens //= 2
            continue
        b += n
        if b == len(order) or b // 50 != (b - n) // 50:
            log(f"  {b}/{len(order)} pools ({time.time() - start:.0f}s)")
    return probs


def write_outputs(out_dir: Path, name: str, model_id: str, records: list[dict], probs: np.ndarray, info: dict) -> dict:
    """work/teachers/<name>/<split>.npz + .json in the format rerank.q.llmteach writes (read by rerank.q.dense)."""
    out_dir = Path(out_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for split in dict.fromkeys(r["split"] for r in records):
        ix = [i for i, r in enumerate(records) if r["split"] == split]
        rs, pr = [records[i] for i in ix], probs[ix]
        offs = np.cumsum([0] + [len(r["pids"]) for r in rs])
        meta = {"model": model_id, "prompt_version": PROMPT_VERSION, "passage_tokens": PASSAGE_TOKENS,
                "split": split.removesuffix("-shuf"), "shuffle": split.endswith("-shuf"), "pools": len(rs), **info}
        np.savez_compressed(out_dir / f"{split}.npz", meta=json.dumps(meta), qid=np.array([r["qid"] for r in rs]),
                            offs=offs, pid=np.array([p for r in rs for p in r["pids"]]), probs=pr)
        n_rel = np.array([r["n_rel"] for r in rs], float)
        exp = pr @ np.arange(10)
        meta["count_mae_vs_judged"] = round(float(np.mean(np.abs(exp - np.minimum(n_rel, 9)))), 3)
        meta["answerability_brier"] = round(float(np.mean(((1 - pr[:, 0]) - (n_rel > 0)) ** 2)), 4)
        meta["mean_expected_count"], meta["mean_judged_count"] = round(float(exp.mean()), 2), round(float(n_rel.mean()), 2)
        (out_dir / f"{split}.json").write_text(json.dumps(meta, indent=2))
        report[split] = {k: meta[k] for k in ("pools", "count_mae_vs_judged", "answerability_brier",
                                               "mean_expected_count", "mean_judged_count")}
    return report
