"""Train and audit recent external baselines on the frozen paper protocol.

No execution without --execute. Incomplete training is archived and restarted
from the original seed; completed training resumes only held-out evaluation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import yaml
from torch import nn

from data.standardization import FixedVariableStandardizer, observation_fingerprint, selection_manifest
from data.tep_dataset import build_tep_datasets_from_config, build_tep_protocol_test_sets_from_config
from data.tep_hetero_graph import TEPGraphDataset
from eval import evaluate, forward_graph_batch
from models.common import extended_x_dict
from models.recent_baselines import RecentBaseline
from scripts.run_input_ablation import _selected, _checkpoint_hash
from scripts.run_paper_revision import configured, setup
from scripts.run_protocol import _loader, _save_artifacts, _safe_name
from train import fit
from utils import create_logger, load_checkpoint
from utils.experiment_manifest import fingerprint, source_manifest

CONFIG = ROOT / 'configs/recent_comparison.yaml'


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def sources():
    result = source_manifest(ROOT)
    extras = list((ROOT / 'third_party/gnn_tam').glob('*.py'))
    extras += list((ROOT / 'configs').glob('*.yaml'))
    extras += [ROOT / 'third_party/gnn_tam/LICENSE', ROOT / 'run_local.sh']
    for path in extras:
        result['files'][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    result['sha256'] = fingerprint(result['files'])
    return result


def reference_paths(protocol, seed):
    if protocol == 'protocol_1':
        training = ROOT / f'results/paper_revision_20261115/protocol_1/qc_full/seed_{seed}'
        testing = training
    else:
        training = ROOT / f'results/qc_hgt_input_abcd/protocol_2/C/seed_{seed}'
        testing = ROOT / f'results/paper_revision_20261115/protocol_2/input_C/seed_{seed}'
    return training, testing


def assert_reference(protocol, seed, ex, dc, subsets, scaler):
    training, testing = reference_paths(protocol, seed)
    original = read(training / 'manifest.json')
    if not read(training / 'result.json')['complete'] or not read(testing / 'test_result.json')['complete']:
        raise ValueError('QC-HGT reference must be complete')
    for field, value in [('training', ex['training']), ('sampling', ex['sampling'])]:
        if original['experiment'][field] != value:
            raise ValueError(f'Reference {field} mismatch')
    if original['data_config'] != dc or original['scaler'] != scaler.to_dict():
        raise ValueError('Reference data configuration/scaler mismatch')
    selections = {split: selection_manifest(ds) for split, ds in subsets.items()}
    observations = {split: observation_fingerprint(ds) for split, ds in subsets.items()}
    for split in subsets:
        if selections[split]['sha256'] != original['selections'][split]['sha256']:
            raise ValueError(f'Reference {split} window selection mismatch')
        expected = original.get('observations', original.get('selected_observations_sha256'))
        if observations[split] != expected[split]:
            raise ValueError(f'Reference {split} observations mismatch')
    return selections, observations, {
        'training_manifest': str((training / 'manifest.json').relative_to(ROOT)),
        'training_manifest_sha256': _checkpoint_hash(training / 'manifest.json'),
        'test_result': str((testing / 'test_result.json').relative_to(ROOT)),
        'test_result_sha256': _checkpoint_hash(testing / 'test_result.json'),
        'data_config_training_sampling_scaler_selections_observations_match': True,
    }


def test_model(model, scaler, ex, dc, seed, out, checkpoint_hash):
    path = out / 'test_result.json'
    _, ref_dir = reference_paths(dc['protocols']['active'], seed)
    reference = read(ref_dir / 'test_result.json')
    names = reference['expected_scenarios']
    result = read(path) if path.exists() else {
        'complete': False, 'scope': 'held_out_test', 'seed': seed,
        'protocol': dc['protocols']['active'], 'checkpoint_sha256': checkpoint_hash,
        'scaler': scaler.to_dict(), 'evaluations': {}, 'selections': {},
        'expected_scenarios': names, 'reference_selections_match': True,
    }
    if result['checkpoint_sha256'] != checkpoint_hash or result['expected_scenarios'] != names:
        raise ValueError('Cannot resume evaluation with a different checkpoint/protocol')
    if result['complete']:
        if set(result['evaluations']) != set(names):
            raise ValueError('Incomplete scenario list marked complete')
        return
    tests = build_tep_protocol_test_sets_from_config(dc, seed)
    for name in names:
        if name in result['evaluations']:
            if result['selections'][name]['sha256'] != reference['selections'][name]['sha256']:
                raise ValueError('Saved reference test selection mismatch')
            continue
        selected = _selected(tests[name], 'test', ex)
        selection = selection_manifest(selected)
        if selection['sha256'] != reference['selections'][name]['sha256']:
            raise ValueError(f'Test selection differs from QC-HGT: {name}')
        graph = TEPGraphDataset(selected, ex['graph'], homogeneous=False, standardizer=scaler)
        metrics = evaluate(model, _loader(graph, 'test', seed, ex), torch.device('cuda'), 21,
                           metric_config=ex['evaluation']['metrics'],
                           artifact_config={'enabled': True, 'max_samples': 2000, 'seed': seed})
        arrays = metrics.pop('_artifacts', None)
        if arrays:
            _save_artifacts(out / ('predictions_' + _safe_name(name) + '.npz'), arrays,
                            {'scenario': name, 'seed': seed, 'checkpoint_sha256': checkpoint_hash})
        result['selections'][name] = selection
        result['evaluations'][name] = metrics
        write(path, result)
        print('TEST', name, 'accuracy', metrics['accuracy'], 'macro_f1', metrics['macro_f1'], flush=True)
    result['complete'] = True
    write(path, result)


def preflight(model, kind, spec, scaler, graphs, ex, seed, device):
    model.to(device).train()
    batch = next(iter(_loader(graphs['train'], 'train', seed, ex))).to(device)
    x = extended_x_dict(batch)
    torch.testing.assert_close(model.input_windows(x)[0],
                               scaler.transform(x['__raw_window__'][0], x['__observed_mask__'][0]),
                               rtol=0, atol=0)
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    logits, joint, _ = forward_graph_batch(model, batch)
    loss = joint if joint is not None else nn.functional.cross_entropy(logits, batch.y.reshape(-1))
    if logits.shape != (batch.num_graphs, 21) or not torch.isfinite(loss):
        raise AssertionError('Bad logits/loss')
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    if not all(g is not None and torch.isfinite(g).all() for g in gradients):
        raise AssertionError('Missing or nonfinite gradient')
    if kind == 'lgf_mltg' and model.backbone.assignment.linear.weight.grad.abs().sum() == 0:
        raise AssertionError('No gradient to soft pooling')
    torch.optim.AdamW(model.parameters(), lr=0.001).step()
    model.eval()
    with torch.no_grad():
        def logits_of(inputs):
            output = model(inputs, {})
            return output['logits'] if isinstance(output, dict) else output
        expected = logits_of(x)
        without_targets = {k: v for k, v in x.items() if k not in ('__y__', '__quality_target_dict__')}
        torch.testing.assert_close(logits_of(without_targets), expected, rtol=0, atol=0)
        small = {**without_targets, '__raw_window__': x['__raw_window__'][:3],
                 '__observed_mask__': x['__observed_mask__'][:3],
                 '__scaler_fingerprint__': [scaler.fingerprint] * 3}
        torch.testing.assert_close(logits_of(small), expected[:3], rtol=2e-4, atol=2e-5)
        missing = {**small, '__raw_window__': torch.full_like(small['__raw_window__'], float('nan')),
                   '__observed_mask__': torch.zeros_like(small['__observed_mask__'])}
        if not torch.isfinite(logits_of(missing)).all():
            raise AssertionError('Missing input produced nonfinite predictions')
        restored = RecentBaseline(kind, spec, scaler, model.window_length).to(device).eval()
        restored.load_state_dict(model.state_dict())
        output = restored(x, {})
        torch.testing.assert_close(output['logits'] if isinstance(output, dict) else output,
                                   expected, rtol=0, atol=0)
        try:
            model({**x, '__scaler_fingerprint__': ['wrong']}, {})
        except ValueError:
            pass
        else:
            raise AssertionError('Scaler mismatch was accepted')
    torch.cuda.synchronize()
    return {'passed': True, 'batch_size': batch.num_graphs, 'loss': float(loss.detach()),
            'parameters': sum(p.numel() for p in model.parameters()),
            'elapsed_seconds': time.perf_counter() - start,
            'peak_cuda_memory_bytes': torch.cuda.max_memory_allocated(),
            'checks': ['train-only scaler parity', 'finite forward/backward/optimizer',
                       'all parameters receive gradients', 'logits independent of labels/quality targets',
                       'evaluation batch composition invariance', 'fully missing input finite',
                       'state_dict restore parity', 'reject mismatched scaler']}


def run(args):
    plan = yaml.safe_load(CONFIG.read_text())
    spec = plan['models'][args.kind]
    ex, dc = configured('qc_full', args.protocol, args.seed)
    device = setup(args.seed, ex, dc)
    datasets = build_tep_datasets_from_config(dc, args.seed, print_leakage_report=True)
    subsets = {s: _selected(datasets[s], s, ex) for s in ('train', 'val')}
    scaler = FixedVariableStandardizer.fit(subsets['train'], 1e-6)
    selections, observations, reference = assert_reference(args.protocol, args.seed, ex, dc, subsets, scaler)
    print('REFERENCE MATCH', args.protocol, args.seed, flush=True)
    graphs = {s: TEPGraphDataset(ds, ex['graph'], homogeneous=False, standardizer=scaler)
              for s, ds in subsets.items()}
    model = RecentBaseline(args.kind, spec, scaler, dc['window']['length'])
    identity = {'kind': args.kind, 'protocol': args.protocol, 'seed': args.seed,
                'experiment': ex, 'data_config': dc, 'external_model': spec,
                'scaler': scaler.to_dict(), 'sources': sources(), 'reference': reference,
                'selections': selections, 'observations': observations,
                'environment': {'python': platform.python_version(), 'torch': str(torch.__version__),
                                'gpu': torch.cuda.get_device_name()}}
    identity['experiment_fingerprint'] = fingerprint(identity)
    if args.action == 'preflight':
        report = preflight(model, args.kind, spec, scaler, graphs, ex, args.seed, device)
        report.update(reference=reference, source_sha256=identity['sources']['sha256'],
                      source_files=identity['sources']['files'])
        write(ROOT / plan['control_directory'] / f'preflight_{args.protocol}_{args.kind}_{args.seed}.json', report)
        print('PREFLIGHT PASS', args.protocol, args.kind, json.dumps(report), flush=True)
        return
    out = ROOT / plan['output_directory'] / args.protocol / args.kind / f'seed_{args.seed}'
    if out.exists():
        old = read(out / 'manifest.json')
        for key in ('kind', 'protocol', 'seed', 'experiment', 'data_config', 'external_model',
                    'scaler', 'selections', 'observations', 'reference', 'environment'):
            if old[key] != identity[key]:
                raise ValueError(f'Resume identity mismatch: {key}')
        if old['sources']['files'] != identity['sources']['files']:
            raise ValueError('Source changed; use a new experiment directory')
        result = read(out / 'result.json') if (out / 'result.json').exists() else {'complete': False}
        if result['complete']:
            if _checkpoint_hash(out / 'best.pt') != result['checkpoint_sha256']:
                raise ValueError('Checkpoint changed')
            model.to(device)
            load_checkpoint(out / 'best.pt', model, device,
                            expected_fingerprint=old['experiment_fingerprint'])
            test_model(model, scaler, ex, dc, args.seed, out, result['checkpoint_sha256'])
            return
        archive = ROOT / plan['control_directory'] / 'interrupted' / args.protocol / args.kind
        archive.mkdir(parents=True, exist_ok=True)
        out.rename(archive / (out.name + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')))
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'manifest.json', identity)
    write(out / 'scaler.json', scaler.to_dict())
    result = {'complete': False, 'scope': 'training_validation', 'kind': args.kind,
              'protocol': args.protocol, 'seed': args.seed,
              'experiment_fingerprint': identity['experiment_fingerprint'],
              'num_parameters': sum(p.numel() for p in model.parameters())}
    write(out / 'result.json', result)
    logger = create_logger(f'recent.{args.protocol}.{args.kind}.{args.seed}', out / 'training.log', 'INFO')
    start = time.perf_counter()
    trained = fit(model, _loader(graphs['train'], 'train', args.seed, ex),
                  _loader(graphs['val'], 'val', args.seed, ex), device, 21, ex,
                  out / 'best.pt', logger, checkpoint_metadata=identity)
    result.update(complete=True, validation=trained['best_validation'], best_epoch=trained['best_epoch'],
                  actual_epochs=len(trained['history']),
                  training_seconds_including_validation=time.perf_counter() - start,
                  checkpoint_sha256=_checkpoint_hash(out / 'best.pt'))
    write(out / 'history.json', {'epochs': trained['history']})
    write(out / 'result.json', result)
    test_model(model, scaler, ex, dc, args.seed, out, result['checkpoint_sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['preflight', 'train'])
    parser.add_argument('--kind', required=True, choices=['gnn_tam', 'lgf_mltg'])
    parser.add_argument('--protocol', required=True, choices=['protocol_1', 'protocol_2'])
    parser.add_argument('--seed', type=int, choices=range(5), default=0)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.execute:
        run(args)
    else:
        print(json.dumps(vars(args)))
