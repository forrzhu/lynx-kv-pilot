#!/usr/bin/env python3
"""Offline cross-file verification of saved IDs, not the runner's booleans."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
def reject_nonfinite(value):
    raise ValueError(f'Invalid nonfinite JSON number: {value}')
def parse(text):
    return json.loads(text, parse_constant=reject_nonfinite)
def records(name):
    return [parse(x) for x in (root / 'results' / name).read_text().splitlines() if x.strip()]
baseline_rows = records('baselines.jsonl')
assert len(baseline_rows) == 8
baselines = {r['sample_id']: r['tokens'] for r in baseline_rows}
samples = parse((root / 'data/samples.json').read_text())
assert len(samples) == len(baselines) == 8
for s in samples:
    assert s['synthetic'] is True and len(s['input_ids']) == s['actual_length'] == 2048
    assert hashlib.sha256(json.dumps(s['input_ids']).encode()).hexdigest() == s['token_ids_sha256']
main = records('measurements.jsonl')
controls = records('controls.jsonl')
assert len(main) == len(controls) == 32
for group in (main, controls):
    assert {(r['sample_id'],r['draft_length']) for r in group} == {
        (s['sample_id'],m) for s in samples for m in (4,8,16,32)}
    for r in group:
        sid, m = r['sample_id'],r['draft_length']
        draft,predictions = r['draft_tokens'],r['target_predictions']
        assert len(draft) == len(predictions) == m
        k = next((i for i,(d,t) in enumerate(zip(draft,predictions)) if d != t),m)
        assert k == r['accepted_prefix']
        assert r['all_accepted'] == (k == m)
        assert len(r['final_tokens']) == 32
        assert r['final_tokens'] == baselines[sid] and r['final_match'] is True
        assert r['final_tokens'][:k] == draft[:k]
        if k < m:
            assert r['final_tokens'][k] == predictions[k] == r['first_correction_token']
        assert abs(r['verify_and_correct_ms'] - sum(r[x] for x in (
            'verification_ms','cache_crop_ms','target_continue_ms'))) < 1e-7
        if group is controls:
            assert k == m
shorts = parse((root / 'results/short-samples.json').read_text())
short_refs = {s['sample_id']:s['reference_tokens'] for s in shorts}
short_rows = records('correctness.jsonl')
assert len(shorts) == 2 and len(short_rows) == 16
assert {(r['sample_id'],r['draft_length'],r['mode']) for r in short_rows} == {
    (sid,m,mode) for sid in short_refs for m in (4,8,16,32)
    for mode in ('identical_target_control','anchor_draft')}
for r in short_rows:
    assert len(r['final_tokens']) == 32 and r['final_tokens'] == short_refs[r['sample_id']]
    if r['mode'] == 'identical_target_control':
        assert r['accepted_prefix'] == r['draft_length']
assert parse((root / 'results/correctness-gate.json').read_text())['passed']
assert parse((root / 'results/completion.json').read_text())['passed']
assert len(records('preprocessing.jsonl')) == 8
report = {'passed':True,'main_outputs_cross_checked':32,'main_identical_target_controls':32,
          'short_outputs_cross_checked':16,'saved_prompt_ids_hashed':8,
          'method':'independently recomputed prefixes and cross-file token-list equality'}
(root / 'results/artifact-check.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
