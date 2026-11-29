"""Serial, restartable external-comparison queue with source and disk guards."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import traceback

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/recent_comparison.yaml'


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def source_hashes():
    paths = [ROOT / 'train.py', ROOT / 'main.py', ROOT / 'run_local.sh', ROOT / 'requirements.txt']
    for folder in ('data', 'models', 'eval', 'utils', 'scripts', 'third_party/gnn_tam'):
        paths.extend((ROOT / folder).glob('*.py'))
    paths.extend((ROOT / 'configs').glob('*.yaml'))
    paths.append(ROOT / 'third_party/gnn_tam/LICENSE')
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def complete(out):
    train_path, test_path = out / 'result.json', out / 'test_result.json'
    if not train_path.exists() or not test_path.exists():
        return False
    train, test = read(train_path), read(test_path)
    if not train['complete'] or not test['complete']:
        return False
    if train['checkpoint_sha256'] != test['checkpoint_sha256']:
        raise ValueError(f'Train/test checkpoint mismatch: {out}')
    if hashlib.sha256((out / 'best.pt').read_bytes()).hexdigest() != train['checkpoint_sha256']:
        raise ValueError(f'Checkpoint file mismatch: {out}')
    if set(test['evaluations']) != set(test['expected_scenarios']):
        raise ValueError(f'Missing completed test scenarios: {out}')
    return True


def endpoints(evaluations, protocol, metric):
    if protocol == 'protocol_2':
        return {name: evaluations[key][metric] for name, key in (
            ('Clean', 'clean'), ('Seen Degradation', 'protocol_group=known'),
            ('Unseen Combination', 'protocol_group=unseen_combination'))}
    subtypes = {}
    for name in ('gaussian_noise', 'random_missing', 'continuous_missing', 'drift', 'time_shift'):
        values = [m[metric] for key, m in evaluations.items() if key.startswith(name + '=')]
        if len(values) != 4:
            raise ValueError(f'Expected four strengths for {name}')
        subtypes[name] = statistics.mean(values)
    return {'Clean': evaluations['clean'][metric], 'Noise': subtypes['gaussian_noise'],
            'Missing': statistics.mean([subtypes['random_missing'], subtypes['continuous_missing']]),
            'Drift': subtypes['drift'], 'Time Shift': subtypes['time_shift'],
            'Avg. Robustness': statistics.mean(subtypes.values())}


def summarize(plan):
    control, output = ROOT / plan['control_directory'], ROOT / plan['output_directory']
    groups = {}
    comparisons = [(p, m, output / p / m) for p in plan['protocols'] for m in plan['models']]
    old = ROOT / 'results/paper_revision_20261115'
    comparisons += [('protocol_1', m, old / 'protocol_1' / key) for m, key in
                    [('QC-HGT (C)', 'qc_full'), ('HGT + IDs', 'hgt_id'), ('GCN + IDs', 'gcn_id'), ('CNN', 'cnn')]]
    comparisons += [('protocol_2', m, old / 'protocol_2' / key) for m, key in
                    [('QC-HGT (C)', 'input_C'), ('HGT + IDs', 'hgt_id')]]
    rows = []
    for protocol, model, folder in comparisons:
        per_seed = {}
        for seed in plan['seeds']:
            path = folder / f'seed_{seed}' / 'test_result.json'
            if path.exists():
                result = read(path)
                if result['complete']:
                    per_seed[str(seed)] = {metric: endpoints(result['evaluations'], protocol, metric)
                                          for metric in ('accuracy', 'macro_f1', 'far', 'ece', 'nll')}
        group = {'seeds': sorted(map(int, per_seed)), 'five_seeds_complete': len(per_seed) == 5,
                 'per_seed': per_seed, 'aggregates': {}}
        if len(per_seed) == 5:
            for metric in ('accuracy', 'macro_f1', 'far', 'ece', 'nll'):
                for endpoint in per_seed['0'][metric]:
                    values = [per_seed[str(s)][metric][endpoint] for s in plan['seeds']]
                    item = {'mean': statistics.mean(values), 'std_ddof1': statistics.stdev(values), 'n': 5}
                    group['aggregates'].setdefault(metric, {})[endpoint] = item
                    rows.append({'protocol': protocol, 'model': model, 'metric': metric,
                                 'endpoint': endpoint, **item})
        groups[f'{protocol}/{model}'] = group
    # Paired differences use seed-level aggregates, never severity-level SDs.
    for protocol in plan['protocols']:
        reference = groups[f'{protocol}/QC-HGT (C)']
        for model in plan['models']:
            group = groups[f'{protocol}/{model}']
            if not group['five_seeds_complete']:
                continue
            group['paired_difference_external_minus_qc_hgt'] = {}
            for metric, endpoints_ in group['aggregates'].items():
                for endpoint in endpoints_:
                    differences = [group['per_seed'][str(s)][metric][endpoint] -
                                   reference['per_seed'][str(s)][metric][endpoint] for s in plan['seeds']]
                    group['paired_difference_external_minus_qc_hgt'].setdefault(metric, {})[endpoint] = {
                        'mean': statistics.mean(differences), 'std_ddof1': statistics.stdev(differences),
                        'positive_seed_count': sum(d > 0 for d in differences), 'n': 5}
    write(control / 'comparison_summary.json', {'updated_at': now(), 'groups': groups,
          'note': 'Matched protocol and seed; adapted implementations; descriptive comparisons only.'})
    with (control / 'comparison_tables.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=['protocol', 'model', 'metric', 'endpoint', 'mean', 'std_ddof1', 'n'])
        writer.writeheader()
        writer.writerows(rows)
    return groups


def run(plan):
    control, output = ROOT / plan['control_directory'], ROOT / plan['output_directory']
    control.mkdir(parents=True, exist_ok=True)
    with (control / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tasks = [(protocol, model, seed) for seed in plan['seeds']
                 for protocol in plan['protocols'] for model in plan['models']]
        frozen = source_hashes()
        frozen_path = control / 'frozen_sources.json'
        if frozen_path.exists() and read(frozen_path) != frozen:
            raise ValueError('Frozen source/config mismatch; inspect before changing the experiment')
        for protocol in plan['protocols']:
            for model in plan['models']:
                report = read(control / f'preflight_{protocol}_{model}_0.json')
                if not report['passed']:
                    raise ValueError('Preflight did not pass')
                for path, digest in report['source_files'].items():
                    if frozen.get(path) != digest:
                        raise ValueError(f'Preflight is stale: {path}')
        write(frozen_path, frozen)
        write(control / 'plan.json', {'frozen_at': now(), 'config': plan, 'tasks': tasks,
              'total_training_runs': len(tasks), 'test_tuning': False})
        state = {'supervisor_pid': os.getpid(), 'status': 'starting', 'started_at': now(),
                 'total_tasks': len(tasks), 'completed_tasks': 0, 'active_stage': None, 'stages': {}}
        def heartbeat():
            state.update(updated_at=now(), disk_free_bytes=shutil.disk_usage(ROOT).free)
            write(control / 'status.json', state)
        def interrupted(signum, frame):
            raise RuntimeError(f'Supervisor received signal {signum}')
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        child = None
        try:
            for protocol, model, seed in tasks:
                if source_hashes() != frozen:
                    raise ValueError('Source/config changed; queue stopped')
                name = f'{protocol}_{model}_{seed}'
                out = output / protocol / model / f'seed_{seed}'
                if complete(out):
                    state['stages'][name] = {'status': 'complete', 'retained': True}
                    state['completed_tasks'] += 1
                    heartbeat()
                    continue
                if shutil.disk_usage(ROOT).free < plan['disk']['minimum_start_free_bytes']:
                    raise RuntimeError('Less than 1 GiB free before next run')
                cmd = ['bash', str(ROOT / 'run_local.sh'), '-u', 'scripts/run_recent_comparison.py',
                       'train', '--protocol', protocol, '--kind', model, '--seed', str(seed), '--execute']
                print(now(), 'START', name, flush=True)
                with (control / (name + '.console.log')).open('a') as log:
                    child = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    record = {'pid': child.pid, 'started_at': now(), 'status': 'running', 'command': cmd}
                    state['stages'][name] = record
                    state.update(status='running', active_stage=name)
                    heartbeat()
                    while child.poll() is None:
                        if shutil.disk_usage(ROOT).free < plan['disk']['minimum_running_free_bytes']:
                            raise RuntimeError('Free disk below 512 MiB')
                        heartbeat()
                        try:
                            child.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            pass
                    record.update(exit_code=child.returncode, finished_at=now())
                    if child.returncode != 0 or not complete(out):
                        record['status'] = 'failed'
                        raise RuntimeError(f'{name} failed; inspect its console log')
                    record['status'] = 'complete'
                state['completed_tasks'] += 1
                summarize(plan)
                heartbeat()
                print(now(), 'FINISH', name, flush=True)
            summarize(plan)
            state.update(status='complete', active_stage=None, finished_at=now())
            heartbeat()
        except BaseException as error:
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            state.update(status='failed', error=str(error), finished_at=now())
            heartbeat()
            traceback.print_exc()
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'summary', 'status'])
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    plan = yaml.safe_load(CONFIG.read_text())
    if args.action == 'summary':
        summary = summarize(plan)
        print(json.dumps({k: v['seeds'] for k, v in summary.items()}))
    elif args.action == 'status':
        path = ROOT / plan['control_directory'] / 'status.json'
        print(path.read_text() if path.exists() else 'Not started')
    elif args.execute:
        run(plan)
    else:
        print(yaml.safe_dump(plan, allow_unicode=True))
