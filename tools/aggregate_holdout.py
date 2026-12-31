"""Pool holdout errors over tracking frames and list every visible miss."""
import argparse
import json
from pathlib import Path

import numpy as np

import body_holdout as test
import body_synth as scene


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',type=Path,required=True)
    folder = p.parse_args().dir
    source = folder/'holdout_metrics.json'
    report = json.loads(source.read_text())
    manifest = folder/'manifest.json'
    if (report['manifest_sha256'] != scene.sha(manifest)
            or test.hashes(folder) != json.loads(manifest.read_text())):
        raise ValueError('Holdout fixture changed')
    stable, observed, missing = [], [], []
    for case,params in test.CASES.items():
        test.setup(*params[:2])
        truth = json.loads((folder/f'{case}.json').read_text())['frames']
        pred = folder/f'{case}.jsonl'
        if report['prediction_sha256'][case] != scene.sha(pred):
            raise ValueError('Prediction changed')
        for g,line in zip(truth,pred.read_text().splitlines(),strict=True):
            r = json.loads(line)
            b = r['body']
            if not g['visible_faces']:
                continue
            if not b:
                missing.append(dict(case=case,frame=g['frame'],
                       pose_status=[d['pose']['status'] for d in r['detections']]))
            else:
                observed.append(scene.errors(g,b))
                if g['age']>=scene.WARM and b['state']=='tracking':
                    stable.append(observed[-1])
    cols = ('frames','visible','output','tracking','outputs_while_hidden')
    cases = report['cases'].values()
    summary = {k:sum(c['overall'][k] for c in cases) for k in cols}
    summary.update(source_sha256=scene.sha(source),visible_missing=missing,
                   stable_eligible=sum(c['stable_eligible'] for c in cases),
                   stable_count=len(stable))
    for label, rows in [('all_output_errors', observed), ('stable_errors', stable)]:
        summary[label] = {}
        for key in rows[0] if rows else []:
            values = [r[key] for r in rows]
            summary[label][key] = dict(mae=float(np.mean(values)),
                                       p95=float(np.percentile(values,95)), max=float(np.max(values)))
    test.write(folder/'holdout_pooled.json',summary)


if __name__=='__main__':
    main()
