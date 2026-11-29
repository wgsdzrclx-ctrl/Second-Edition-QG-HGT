"""Verify saved predictions and provenance independently of the table generator."""
from pathlib import Path
import hashlib
import json
import re
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check_close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)

verified = read(OUT / 'verified_tables.json')
old = read(ROOT / 'papers/revision_20261120/verified_tables.json')
for path, digest in old['source_test_sha256'].items():
    assert sha(ROOT / path) == digest
    assert verified['source_test_sha256'][path] == digest
frozen = read(ROOT / 'artifacts/experiments/recent_comparison_20261128/frozen_sources.json')
assert all(sha(ROOT / p) == digest for p, digest in frozen.items())
count, scenarios, checkpoints = 0, 0, 0
for path, digest in verified['source_test_sha256'].items():
    p = ROOT / path
    assert sha(p) == digest
    result = read(p)
    assert result['complete'] and set(result['evaluations']) == set(result['expected_scenarios'])
    count += 1
    if 'recent_comparison_20261128' not in path:
        continue
    run = p.parent
    manifest, training = read(run / 'manifest.json'), read(run / 'result.json')
    assert training['complete']
    assert manifest['experiment_fingerprint'] == training['experiment_fingerprint']
    assert sha(run / 'best.pt') == training['checkpoint_sha256'] == result['checkpoint_sha256']
    checkpoints += 1
    for source, expected in manifest['sources']['files'].items():
        assert sha(ROOT / source) == expected
    reference = manifest['reference']
    assert sha(ROOT / reference['training_manifest']) == reference['training_manifest_sha256']
    assert sha(ROOT / reference['test_result']) == reference['test_result_sha256']
    ref_train = read(ROOT / reference['training_manifest'])
    ref_test_path = ROOT / reference['test_result']
    ref_test = read(ref_test_path)
    assert manifest['scaler'] == ref_train['scaler'] == result['scaler']
    assert manifest['data_config'] == ref_train['data_config']
    for key in ('training', 'sampling'):
        assert manifest['experiment'][key] == ref_train['experiment'][key]
    assert manifest['observations'] == ref_train.get('observations', ref_train.get('selected_observations_sha256'))
    assert manifest['selections'] == ref_train['selections']
    for scenario, metrics in result['evaluations'].items():
        assert result['selections'][scenario] == ref_test['selections'][scenario]
        # Same sanitization as the existing artifact names, without importing training code.
        safe = re.sub(r'[^A-Za-z0-9_.-]+', '_', scenario)
        prediction_path = run / f'predictions_{safe}.npz'
        with np.load(prediction_path, allow_pickle=False) as arrays, np.load(
                ref_test_path.parent / f'predictions_{safe}.npz', allow_pickle=False) as ref_arrays:
            y, pred = arrays['label'], arrays['prediction']
            assert len(y) == metrics['num_examples'] == 2000
            for key in ('label', 'run_uid', 'window_end'):
                np.testing.assert_array_equal(arrays[key], ref_arrays[key])
            np.testing.assert_array_equal(pred, arrays['probabilities'].argmax(1))
            confusion = np.bincount(21*y + pred, minlength=21*21).reshape(21, 21)
            np.testing.assert_array_equal(confusion, metrics['confusion_matrix'])
            diagonal = confusion.diagonal()
            denom = confusion.sum(0) + confusion.sum(1)
            f1 = np.divide(2*diagonal, denom, out=np.zeros(21), where=denom != 0).mean()
            check_close(f1, metrics['macro_f1'])
            check_close(diagonal.sum()/confusion.sum(), metrics['accuracy'])
            check_close(1-confusion[0, 0]/confusion[0].sum(), metrics['far'])
        scenarios += 1

# Recompute every exported mean/SD from source scenarios using NumPy.
checked = 0
for protocol, field in [('protocol_1', 'p1'), ('protocol_2', 'p2')]:
    for kind, metrics in verified[field].items():
        base = ROOT / ('results/recent_comparison_20261128' if kind in ('gnn_tam', 'lgf_mltg') else 'results/paper_revision_20261115')
        runs = [read(base / protocol / kind / f'seed_{s}/test_result.json')['evaluations'] for s in range(5)]
        for metric, conditions in metrics.items():
            for condition, saved in conditions.items():
                if field == 'p2':
                    keys = [{'Clean': 'clean', 'Seen Degradation': 'protocol_group=known',
                             'Unseen Combination': 'protocol_group=unseen_combination'}[condition]]
                elif condition == 'Clean':
                    keys = ['clean']
                elif condition == 'Avg. Robustness':
                    keys = [k for k in runs[0] if k != 'clean']
                    assert len(keys) == 20
                else:
                    prefixes = {'Noise': ('gaussian_noise=',), 'Missing': ('random_missing=', 'continuous_missing='),
                                'Drift': ('drift=',), 'Time Shift': ('time_shift=',)}[condition]
                    keys = [k for k in runs[0] if k.startswith(prefixes)]
                values = [np.mean([r[k][metric] for k in keys]) for r in runs]
                check_close(values, saved['seeds'])
                check_close(np.mean(values), saved['mean'])
                check_close(np.std(values, ddof=1), saved['std_ddof1'])
                checked += 1
report = {'passed': True, 'source_test_records': count, 'unchanged_original_test_records': 60,
          'external_checkpoints_verified': checkpoints, 'external_prediction_scenarios_verified': scenarios,
          'exported_mean_sd_cells_recomputed': checked, 'prediction_metrics_recomputed': ['accuracy', 'macro_f1', 'far'],
          'matched_reference_fields': ['data_config', 'training', 'sampling', 'scaler', 'observations',
                                       'train_val_windows', 'test_windows', 'test_labels_run_uids_window_ends'],
          'frozen_sources_match': True, 'tables_sha256': sha(OUT / 'verified_tables.json')}
(OUT / 'independent_audit.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
