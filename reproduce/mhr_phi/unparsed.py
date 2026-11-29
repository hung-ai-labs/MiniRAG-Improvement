"""DEVIATIONS.md 2026-11-21: the 2026-11-18 SET `unparsed` rule, applied to every Phi row's judging.

A (query, pass) whose journal holds at least CYCLES parse_failed records and no ok record is read as label
`unparsed`. judge_run then stops re-asking it, its summary counts it in n but in none of accurate/error/neither,
and judge_run.majority over three `unparsed` labels is `unparsed`. The parser, prompt and journal on disk are
unchanged; no free-text reply is mapped to a label. Records keep 'status': 'ok' so the frozen row composers accept
them, and carry 'unparsed_rule' and 'parse_failed_cycles' so every such slot stays visible.
"""
from collections import Counter
import json
from pathlib import Path

CYCLES = 5  # as in reproduce/mhr_set/deferred.py UNPARSED_CYCLES
RULE = 'unparsed: >= 5 parse_failed cycles (DEVIATIONS.md 2026-11-21, from the 2026-11-18 SET amendment)'


def _parse_failed_counts(path):
    counts = Counter()
    for line in Path(path).read_text(encoding='utf-8').split('\n'):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # a torn last line, as judge_run.read_records allows
        if record.get('status') == 'parse_failed':
            counts[(record['query_id'], record['pass'])] += 1
    return counts


def install(judge_run):
    original = judge_run.read_records
    if getattr(original, '_phi_unparsed', False):
        return

    def read_records(path):
        latest = original(path)
        stuck = [key for key, record in latest.items() if record.get('status') == 'parse_failed']
        if stuck:
            counts = _parse_failed_counts(path)
            for key in stuck:
                if counts[key] >= CYCLES:
                    latest[key] = latest[key] | {'status': 'ok', 'label': 'unparsed', 'unparsed_rule': RULE,
                                                 'parse_failed_cycles': counts[key]}
        return latest

    read_records._phi_unparsed = True
    read_records.__wrapped__ = original  # the JSONL reader (reproduce/mhr_phi/jsonl.py) it builds on
    judge_run.read_records = read_records
