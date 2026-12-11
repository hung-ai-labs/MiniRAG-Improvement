"""Check the health of a MiniRAG index immediately after indexing (any dataset, any SLM). 0 API calls.

Counts chunks with zero extracted entities, broken down by chunk length. This detects the
LongRoPE bug when serving Phi-3.5 on vLLM (see modal_slm_phi.py), which hits long chunks
first because their extraction prompts exceed 4,096 positions.

    python -m reproduce.index_health ./LiHua-World-phi-ropefix
    python -m reproduce.index_health ./my-new-index --max-zero 0.05   # exit 1 if > 5% empty chunks

LiHua-World reference numbers:
    Phi, unpatched server     167/516 empty chunks (32%); >= 800 tokens: 85/116 empty (discarded)
    Phi, patched server         4/516 empty (0.8%); >= 800 tokens: 3/116
    Qwen2.5-3B                  9/514 empty (1.8%)
"""
import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

BUCKETS = ((0, 300), (300, 800), (800, 10 ** 9))


def health(workdir):
    workdir = Path(workdir)
    chunks = json.loads((workdir / 'kv_store_text_chunks.json').read_text())
    ns = {'g': 'http://graphml.graphdrawing.org/xmlns'}
    root = ET.parse(workdir / 'graph_chunk_entity_relation.graphml').getroot()
    keys = {k.get('id'): (k.get('for'), k.get('attr.name')) for k in root.findall('g:key', ns)}
    covered, nodes, edges = set(), 0, 0
    for el in root.iter():
        tag = el.tag.split('}')[-1]
        nodes += tag == 'node'
        edges += tag == 'edge'
        if tag == 'data' and keys.get(el.get('key'), (None, None))[1] == 'source_id' and el.text:
            covered.update(s for s in re.split(r'<SEP>', el.text) if s.startswith('chunk-'))
    rows = []
    for lo, hi in BUCKETS:
        ids = [c for c, r in chunks.items() if lo <= r.get('tokens', 0) < hi]
        rows.append((lo, hi, len(ids), sum(c not in covered for c in ids)))
    zero = sum(c not in covered for c in chunks)
    return {'chunks': len(chunks), 'zero_entity_chunks': zero, 'nodes': nodes, 'edges': edges, 'by_length': rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('workdir')
    ap.add_argument('--max-zero', type=float, default=0.05, help='max acceptable empty-chunk ratio (default 5%%)')
    a = ap.parse_args()
    h = health(a.workdir)
    rate = h['zero_entity_chunks'] / max(h['chunks'], 1)
    print(f"{a.workdir}: {h['chunks']} chunks, {h['nodes']} nodes, {h['edges']} edges, "
          f"{h['zero_entity_chunks']} empty-entity chunks ({100 * rate:.1f}%)")
    for lo, hi, n, z in h['by_length']:
        label = f'>= {lo}' if hi > 10 ** 8 else f'{lo}-{hi}'
        print(f'  chunk {label:>8} tokens: {z}/{n} empty')
    long_n, long_z = h['by_length'][-1][2:]
    if rate > a.max_zero or (long_n and long_z / long_n > 2 * a.max_zero):
        print('WARNING: sparse index. If serving Phi-3 / Phi-3.5 on vLLM, verify ROPE_FIX is enabled '
              '(reproduce/modal_slm_phi.py, or reproduce/phi_longrope_fix.py for self-hosted vLLM).')
        sys.exit(1)
    print('OK')


if __name__ == '__main__':
    main()
