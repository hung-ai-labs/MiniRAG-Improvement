"""Experimental mode: rerank candidates with a pretrained cross-encoder (CE1).

OFF BY DEFAULT. Enabled via MINIRAG_RERANK=ce1. When disabled, no code here runs and B2 is unchanged.

Invariants:
- Only REORDERS the given candidate set; never adds/drops chunks or modifies BM25 / vector / RRF / A1@4000;
- Uses no gold labels, Evidence, Type, or LLM calls;
- Raises on failure rather than silently falling back to B2.
"""
import os
import time

MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
MAXLEN = 512
# ce1      : rerank ALL candidates (pre-registered CE1).
# ce1_lite : rerank only the top N_PREFIX candidates in RRF order; keep the tail unchanged
#            (pre-registered CE4). N = 25 is FIXED, not a tunable hyperparameter.
MODES = ("ce1", "ce1_lite")
N_PREFIX = {"ce1": None, "ce1_lite": 25}

_STATE = {}


def _load():
    """Load state dict into RAM instead of mmap: from_pretrained triggers SIGBUS with
    torch 2.14.0 + transformers 5.16.1 on macOS arm64."""
    if "model" in _STATE:
        return _STATE
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoTokenizer, BertForSequenceClassification

    path = snapshot_download(MODEL, revision=REVISION)
    tok = AutoTokenizer.from_pretrained(path)
    sd = {k: v.clone() for k, v in load_file(os.path.join(path, "model.safetensors")).items()}
    model = BertForSequenceClassification(AutoConfig.from_pretrained(path)).eval()
    missing, _ = model.load_state_dict(sd, strict=False)
    if missing:
        raise RuntimeError(f"CE1: missing weights {missing}")
    device = os.environ.get("MINIRAG_RERANK_DEVICE", "cpu").strip() or "cpu"
    _STATE.update(torch=torch, tok=tok, model=model.to(device), device=device,
                  batch=int(os.environ.get("MINIRAG_RERANK_BATCH", "32")))
    return _STATE


def _windows(ids, texts, qlen, tok, cache):
    """MaxP sliding window: window = 512 - len(q) - 3 wordpieces, stride = window // 2, take max score."""
    w = MAXLEN - qlen - 3
    if w < 32:
        raise RuntimeError(f"CE1: query too long ({qlen} wordpieces), no room for chunk")
    step = max(1, w // 2)
    out = []
    for cid in ids:
        if cid not in cache:
            cache[cid] = tok(texts[cid], add_special_tokens=False)["input_ids"]
        t = cache[cid]
        if len(t) <= w:
            out.append((cid, t))
        else:
            out += [(cid, t[s:s + w]) for s in range(0, len(t) - w + step, step) if t[s:s + w]]
    return out


def score(query, ids, texts):
    """Cross-encoder score per chunk. Reads only the question and chunk text."""
    s = _load()
    torch, tok, model = s["torch"], s["tok"], s["model"]
    q_ids = tok(query, add_special_tokens=False)["input_ids"]
    items = _windows(ids, texts, len(q_ids), tok, {})
    best = {}
    for i in range(0, len(items), s["batch"]):
        batch = items[i:i + s["batch"]]
        enc = tok.pad({"input_ids": [[tok.cls_token_id] + q_ids + [tok.sep_token_id] + p + [tok.sep_token_id]
                                     for _, p in batch],
                       "token_type_ids": [[0] * (len(q_ids) + 2) + [1] * (len(p) + 1) for _, p in batch]},
                      return_tensors="pt")
        with torch.no_grad():
            logits = model(**{k: v.to(s["device"]) for k, v in enc.items()}).logits.squeeze(-1).float().cpu()
        for (cid, _), v in zip(batch, logits.tolist()):
            best[cid] = v if cid not in best else max(best[cid], v)
    if set(best) != set(ids):
        raise RuntimeError(f"CE1: missing chunk scores — {len(best)}/{len(ids)}")
    return best


def rerank(mode, query, ids, texts):
    """Return (new_order, elapsed_ms). Ties preserve input RRF order (deterministic).

    Errors are raised loudly rather than swallowed."""
    if mode not in MODES:
        raise ValueError(f"Invalid MINIRAG_RERANK: {mode!r} (valid: {MODES})")
    t0 = time.perf_counter()
    ids = list(ids)
    n = N_PREFIX[mode]
    head, tail = (ids, []) if n is None else (ids[:n], ids[n:])
    s = score(query, head, texts)
    pos = {c: i for i, c in enumerate(head)}
    out = sorted(head, key=lambda c: (-s[c], pos[c])) + tail
    if sorted(out) != sorted(ids):
        raise RuntimeError("CE1: candidate set changed after reranking")
    return out, 1000 * (time.perf_counter() - t0)
