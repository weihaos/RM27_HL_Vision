"""Supplemental checks for the archived BGR predictions. Does not run the detector."""
import hashlib
import json
from collections import Counter
from pathlib import Path

from audit_test import metrics, read_truth


def run(root):
    manifest = root / 'configs/test_manifest.json'
    seal = 'e92177415c4dd428914d6be7ef6d8827beab784b2e8c3c9ff3bc74c02b4654ba'
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != seal:
        raise ValueError('Test manifest changed')
    final = root / 'results/final'
    pairs, scanned = read_truth(manifest,root/'labels/test',final/'bgr')
    primary = metrics(pairs)
    summary = json.loads((final/'test.json').read_text())
    for key in ('tp', 'fp', 'fn', 'localized', 'frames', 'ignored'):
        if primary['total'][key] != summary[key]:
            raise ValueError(f'Mismatch for {key}')
    if any(summary[k] != v for k,v in primary['ratios'].items()):
        raise ValueError('Metric mismatch')
    shifts = {}
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            perturbed = []
            for s, g, ps in pairs:
                targets = []
                for item in g['objects']:
                    l, t, r, b = item['box']
                    targets.append({**item, 'box':[l+dx,t+dy,r+dx,b+dy]})
                perturbed.append((s, {**g, 'objects':targets}, ps))
            shifts[f'{dx},{dy}'] = metrics(perturbed)['total']['tp']
    neg = list(map(json.loads,(final/'negative/legacy_bars.jsonl').read_text().splitlines()))
    if len(neg) != 687 or any(p['frame'] != i for i,p in enumerate(neg)):
        raise ValueError('Incomplete legacy clip')
    neg_labels = json.loads((root/'labels/negative/legacy_bars.json').read_text())
    if [p['frame'] for p in neg_labels] != list(range(0,687,29)) or any(p['objects'] for p in neg_labels):
        raise ValueError('Negative label mismatch')
    predictions = [d for p in neg for d in p['detections']]
    return dict(
        seal=seal, frames=sum(scanned.values()),
        annotated_with_prediction=sum(bool(p) for s,g,p in pairs),
        translated_box_tp=shifts,
        legacy=dict(
            frames=len(neg), frames_with_outputs=sum(bool(r['detections']) for r in neg),
            outputs=len(predictions),
            per_class=Counter(p['team']+'_'+p['label'] for p in predictions),
            inferred=sum(p['inferred'] for p in predictions),
            labelled_frames=len(neg_labels),
            outputs_on_labelled=sum(len(neg[g['frame']]['detections']) for g in neg_labels),
        ))


if __name__ == '__main__':
    print(json.dumps(run(Path('.')), indent=2))
