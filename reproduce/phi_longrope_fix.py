"""LongRoPE fix for Phi-3 / Phi-3.5 when self-hosting vLLM (outside Modal).

modal_slm_phi.py enables this fix by default (ROPE_FIX = True). Use this helper when
serving Phi on your own GPU for any dataset:

    python -m reproduce.phi_longrope_fix                       # print patched vllm serve command
    python -m reproduce.phi_longrope_fix --model microsoft/Phi-3-mini-128k-instruct

Bug (vLLM 0.11.0, phi3_long_rope_scaled_rope.py): selects short vs. long RoPE factors
for the ENTIRE batch via torch.any(positions > original_max_position_embeddings). Under
concurrent batching, a sequence's KV cache mixes two positional encodings and outputs
degrade. A/B test on 96 chunks with 32 concurrent requests: unpatched 96/96 empty chunks,
patched 1/96 (review/phi_rope_ab_20261112/summary.json).

Fix: short_factor = long_factor (single factor set for all positions, matching
llama.cpp/ollama when num_ctx > 4096). Changes serving config only; weights, prompts and
pipeline are unchanged.
After indexing, run `python -m reproduce.index_health <workdir>` to verify index health.
"""
import argparse
import json
import shlex


def rope_overrides(model):
    """JSON for --hf-overrides, or None if the model does not use LongRoPE (Qwen, Llama, ...)."""
    from huggingface_hub import hf_hub_download
    cfg = json.load(open(hf_hub_download(model, 'config.json')))
    rs = cfg.get('rope_scaling') or {}
    if rs.get('type', rs.get('rope_type')) not in ('longrope', 'su'):
        return None
    assert len(rs['long_factor']) == len(rs['short_factor'])
    return json.dumps({'rope_scaling': {**rs, 'short_factor': rs['long_factor']}})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='microsoft/Phi-3.5-mini-instruct')
    ap.add_argument('--max-model-len', type=int, default=32768)
    a = ap.parse_args()
    o = rope_overrides(a.model)
    cmd = ['vllm', 'serve', a.model, '--served-model-name', a.model, 'minirag-slm',
           '--max-model-len', str(a.max_model_len)]
    if o:
        cmd += ['--hf-overrides', o]
    else:
        print(f'# {a.model} does not use LongRoPE: no fix needed')
    print(' '.join(shlex.quote(x) for x in cmd))


if __name__ == '__main__':
    main()
