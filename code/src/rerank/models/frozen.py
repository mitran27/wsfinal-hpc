"""Frozen rerankers that return, per (query, passage) pair, the raw ranking score r_i and a pair vector h_i.

LayaRanker-Q keeps the reranker frozen: r_i fixes the ranking, h_i feeds the decision head.

- QwenReranker (`backbone.kind = "qwen-reranker"`): Qwen3-Reranker's official prompt; r_i = logit("yes") -
  logit("no") at the last position (log-odds of the official yes-probability), h_i = final hidden state
  at that position. Left padding, so the last position is the same token for every row.
- STCrossEncoder (`backbone.kind = "st-crossencoder"`, Ettin rerankers): r_i = the published score,
  h_i = the input of its final linear layer.
- HFSeqCls (`backbone.kind = "hf-seqcls"`, e.g. bge-reranker-v2-m3, gte-reranker-modernbert-base): a transformers
  sequence-classification reranker with one output logit; r_i = that logit, h_i = the input of its final linear layer.

Both expose `hidden_size` and `score_pairs(queries, passages) -> (h [B, H] float32, r [B] float32)` on CPU.
"""

from __future__ import annotations

import torch

QWEN_PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
               "the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
               "<|im_start|>user\n")
QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
QWEN_TASK = "Given a web search query, retrieve relevant passages that answer the query"


def _load_kwargs(cfg) -> dict:
    return {"revision": cfg.fallback_revision} if cfg.fallback_revision else {}


class QwenReranker:
    def __init__(self, cfg, device: torch.device, dtype: torch.dtype) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        kw = _load_kwargs(cfg)
        self.tok = AutoTokenizer.from_pretrained(cfg.fallback, padding_side="left", **kw)
        self.model = AutoModelForCausalLM.from_pretrained(cfg.fallback, torch_dtype=dtype,
                                                          attn_implementation="sdpa", **kw).to(device).eval()
        self.device = device
        self.max_length = cfg.max_length
        self.hidden_size = self.model.config.hidden_size
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")
        self.prefix = self.tok.encode(QWEN_PREFIX, add_special_tokens=False)
        self.suffix = self.tok.encode(QWEN_SUFFIX, add_special_tokens=False)

    def build(self, queries: list[str], passages: list[str]) -> dict:
        """Official format; the body is truncated so prefix and suffix always survive (as in the model card)."""
        body = [f"<Instruct>: {QWEN_TASK}\n<Query>: {q}\n<Document>: {p}" for q, p in zip(queries, passages)]
        enc = self.tok(body, padding=False, truncation="longest_first", return_attention_mask=False,
                       max_length=self.max_length - len(self.prefix) - len(self.suffix))
        enc["input_ids"] = [self.prefix + ids + self.suffix for ids in enc["input_ids"]]
        return self.tok.pad(enc, padding=True, return_tensors="pt")

    @torch.inference_mode()
    def score_pairs(self, queries: list[str], passages: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        enc = self.build(queries, passages).to(self.device)
        h = self.model.model(**enc).last_hidden_state[:, -1, :]     # left padding: the last position is real
        w = self.model.lm_head.weight[[self.yes, self.no]]          # only the two answer rows of the LM head
        yes_no = (h @ w.T).float()
        r = yes_no[:, 0] - yes_no[:, 1]
        return h.float().cpu(), r.cpu()


class STCrossEncoder:
    """A sentence-transformers CrossEncoder (Ettin rerankers): encoder -> CLS -> Dense+GELU -> LayerNorm -> Dense(1).

    The checkpoint keeps the scoring layers in 2_Dense / 3_LayerNorm / 4_Dense, so they are rebuilt here from
    the pinned files; h_i is the input of the final Dense (the vector the published score is linear in).
    """

    def __init__(self, cfg, device: torch.device, dtype: torch.dtype) -> None:
        import json
        from pathlib import Path

        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        root = Path(snapshot_download(cfg.fallback, revision=cfg.fallback_revision,
                                      allow_patterns=["*.json", "model.safetensors", "*/model.safetensors"]))
        mods = [m["type"].rsplit(".", 1)[-1] for m in json.loads((root / "modules.json").read_text())]
        pool = json.loads((root / "1_Pooling/config.json").read_text())["pooling_mode"]
        if mods != ["Transformer", "Pooling", "Dense", "LayerNorm", "Dense"] or pool != "cls":
            raise ValueError(f"{cfg.fallback}: unsupported sentence-transformers layout {mods} pooling {pool}")
        config = AutoConfig.from_pretrained(root)
        if hasattr(config, "reference_compile"):
            config.reference_compile = False
        self.tok = AutoTokenizer.from_pretrained(root)
        self.model = AutoModel.from_pretrained(root, config=config, torch_dtype=dtype,
                                               attn_implementation="sdpa").to(device).eval()
        d2 = load_file(root / "2_Dense/model.safetensors")
        ln = load_file(root / "3_LayerNorm/model.safetensors")
        d4 = load_file(root / "4_Dense/model.safetensors")
        H = config.hidden_size
        self.dense = torch.nn.Linear(H, H, bias=False)
        self.dense.weight.data.copy_(d2["linear.weight"])
        self.norm = torch.nn.LayerNorm(H)
        self.norm.load_state_dict({"weight": ln["norm.weight"], "bias": ln["norm.bias"]})
        self.out = torch.nn.Linear(H, 1)
        self.out.load_state_dict({"weight": d4["linear.weight"], "bias": d4["linear.bias"]})
        for m in (self.dense, self.norm, self.out):
            m.to(device, dtype).eval()
        self.device = device
        self.max_length = cfg.max_length
        # multi-layer variant (backbone.layers = "14,21"): the [CLS] state of those encoder layers is appended to h_i
        # (G7: is the head starved of input?); r_i and the first H columns are exactly the single-layer cache's
        self.layers = [int(x) for x in cfg.layers.split(",") if x.strip()] if getattr(cfg, "layers", "") else []
        if any(not 1 <= x <= config.num_hidden_layers for x in self.layers):
            raise ValueError(f"backbone.layers {self.layers}: the encoder has {config.num_hidden_layers} layers")
        self.hidden_size = H * (1 + len(self.layers))

    @torch.inference_mode()
    def score_pairs(self, queries: list[str], passages: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        enc = self.tok(queries, passages, padding=True, truncation=True,
                       max_length=self.max_length, return_tensors="pt").to(self.device)
        out = self.model(**enc, output_hidden_states=bool(self.layers))
        cls = out.last_hidden_state[:, 0]
        h = self.norm(torch.nn.functional.gelu(self.dense(cls)))
        r = self.out(h)[:, 0]
        if self.layers:                                         # hidden_states[0] is the embedding output
            h = torch.cat([h] + [out.hidden_states[x][:, 0] for x in self.layers], -1)
        return h.float().cpu(), r.float().cpu()


class HFSeqCls:
    """AutoModelForSequenceClassification with num_labels == 1. h_i is captured by a hook on the last Linear layer
    whose output width is 1 (the classifier's output projection), so r_i = w . h_i + b exactly."""

    def __init__(self, cfg, device: torch.device, dtype: torch.dtype) -> None:
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

        config = AutoConfig.from_pretrained(cfg.fallback, revision=cfg.fallback_revision)
        if hasattr(config, "reference_compile"):
            config.reference_compile = False
        if getattr(config, "num_labels", 1) != 1:
            raise ValueError(f"{cfg.fallback}: expected one output logit, got {config.num_labels}")
        self.tok = AutoTokenizer.from_pretrained(cfg.fallback, revision=cfg.fallback_revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            cfg.fallback, revision=cfg.fallback_revision, config=config, torch_dtype=dtype).to(device).eval()
        last = [m for m in self.model.modules() if isinstance(m, torch.nn.Linear) and m.out_features == 1]
        if not last:
            raise ValueError(f"{cfg.fallback}: no 1-output linear layer to read h_i from")
        self.out = last[-1]
        self._h = None
        self.out.register_forward_pre_hook(lambda mod, inp: setattr(self, "_h", inp[0]))
        self.device = device
        self.max_length = cfg.max_length
        self.hidden_size = self.out.in_features

    @torch.inference_mode()
    def score_pairs(self, queries: list[str], passages: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        enc = self.tok(queries, passages, padding=True, truncation=True,
                       max_length=self.max_length, return_tensors="pt").to(self.device)
        r = self.model(**enc).logits[:, 0]
        return self._h.float().cpu(), r.float().cpu()


def load_frozen(cfg, device: torch.device, dtype: torch.dtype):
    if cfg.kind == "qwen-reranker":
        return QwenReranker(cfg, device, dtype)
    if cfg.kind == "st-crossencoder":
        return STCrossEncoder(cfg, device, dtype)
    if cfg.kind == "hf-seqcls":
        return HFSeqCls(cfg, device, dtype)
    raise ValueError(f"backbone kind {cfg.kind!r} is not a frozen reranker")
