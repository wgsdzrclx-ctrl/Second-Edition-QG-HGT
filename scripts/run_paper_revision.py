"""Isolated paper-revision training and held-out evaluation; explicit --execute.

Existing input checkpoints are immutable. C is fixed before test inspection.
Native graph baselines receive fixed scaling and physical identity embeddings;
their architectures remain distinct and are not used as no-module ablations.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import time
import platform

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch import nn
from models import build_model
from models.common import NODE_TYPES, extended_x_dict
from data.standardization import FixedVariableStandardizer, selection_manifest, observation_fingerprint
from data.tep_dataset import build_tep_datasets_from_config, build_tep_protocol_test_sets_from_config
from data.tep_hetero_graph import TEPGraphDataset
from scripts.run_input_ablation import input_plan, _selected, _checkpoint_hash, load_input_checkpoint
from scripts.run_protocol import _loader, _write_json, _safe_name, _save_artifacts
from utils.experiment_manifest import source_manifest, fingerprint
from utils import set_seed, create_logger
from train import fit
from eval import evaluate, forward_graph_batch

KINDS = ('qc_full', 'qc_none', 'qc_quality', 'qc_consistency', 'gcn_id', 'hgt_id', 'cnn')

class IdentityBaseline(nn.Module):
    """Same physical ID dimensions as C; zero variable-ID slot for unit nodes."""
    def __init__(self, name, config, scaler_fingerprint):
        super().__init__()
        self.expected_scaler = scaler_fingerprint
        self.variable_embedding = nn.Embedding(52, 16)
        self.unit_embedding = nn.Embedding(6, 8)
        config = deepcopy(config)
        config['models'][name].update(input_dim=31, input_normalization='none')
        self.backbone = build_model(name, 0, 21, config)
    def forward(self, x, edges):
        actual = x.get('__scaler_fingerprint__')
        if isinstance(actual, str): actual = [actual]
        if not actual or any(v != self.expected_scaler for v in actual):
            raise ValueError('Baseline scaler mismatch')
        out = dict(x)
        for t in NODE_TYPES:
            attrs = x['__representation_attrs__'][t]
            var = (self.variable_embedding(attrs['variable_id'].long()) if t != 'process_unit'
                   else x[t].new_zeros((x[t].shape[0], 16)))
            out[t] = torch.cat((x[t], var, self.unit_embedding(attrs['unit_id'].long())), -1)
        return self.backbone(out, edges)

def configured(kind, protocol, seed):
    _, ex, dc, _ = input_plan(ROOT/'configs/input_ablation.yaml', 'C', protocol, seed)
    if kind.startswith('qc_'):
        q = kind in ('qc_full', 'qc_quality')
        c = kind in ('qc_full', 'qc_consistency')
        ex['models']['qc_hgt']['switches'].update(quality_attention=q, quality_loss=q,
                                                   consistency_attention=c, consistency_loss=c)
        if not q: ex['models']['qc_hgt']['loss_weights']['quality'] = 0.0
        if not c: ex['models']['qc_hgt']['loss_weights']['consistency'] = 0.0
    return ex, dc

def make_model(kind, ex, scaler):
    if kind in ('gcn_id','hgt_id'):
        return IdentityBaseline(kind.split('_')[0], ex, scaler.fingerprint)
    return build_model('cnn' if kind == 'cnn' else 'qc_hgt', 0, 21, ex)

def setup(seed, ex, dc):
    set_seed(seed, dc['experiment']['seeds'], True, False)
    torch.set_num_threads(int(ex['runtime']['cpu_threads']))
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    return torch.device('cuda')

def verify_original(run):
    result = json.loads((run/'result.json').read_text())
    manifest = json.loads((run/'manifest.json').read_text())
    if not result['complete'] or result['experiment_fingerprint'] != manifest['experiment_fingerprint']:
        raise ValueError('Original run incomplete/mismatched')
    for path, expected in manifest['sources']['files'].items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Original source changed: {path}')
    if _checkpoint_hash(run/'best.pt') != result['checkpoint_sha256']:
        raise ValueError('Original checkpoint hash mismatch')
    return result, manifest

def evaluate_tests(model, scaler, ex, dc, seed, out, checkpoint_hash):
    path = out/'test_result.json'
    if path.exists(): raise FileExistsError(path)
    result = dict(complete=False, scope='held_out_test', seed=seed,
                  protocol=dc['protocols']['active'], checkpoint_sha256=checkpoint_hash,
                  scaler=scaler.to_dict() if scaler else None, evaluations={}, selections={})
    _write_json(path, result, 2)
    protocol = dc['protocols']['active']
    tests = build_tep_protocol_test_sets_from_config(dc, seed)
    # P2 primary endpoints were frozen before observing any held-out metrics.
    names = ([n for n in tests if not n.startswith('protocol_group=')] if protocol=='protocol_1'
             else ['clean','protocol_group=known','protocol_group=unseen_combination'])
    result['expected_scenarios'] = names
    for name in names:
        selected = _selected(tests[name], 'test', ex)
        result['selections'][name] = selection_manifest(selected)
        graph = TEPGraphDataset(selected, ex['graph'], homogeneous=False, standardizer=scaler)
        metrics = evaluate(model, _loader(graph, 'test', seed, ex), torch.device('cuda'), 21,
                           metric_config=ex['evaluation']['metrics'],
                           artifact_config={'enabled': True, 'max_samples': 2000, 'seed': seed})
        arrays = metrics.pop('_artifacts', None)
        if arrays: _save_artifacts(out/('predictions_'+_safe_name(name)+'.npz'), arrays,
                                   {'scenario':name,'seed':seed,'checkpoint_sha256':checkpoint_hash})
        result['evaluations'][name] = metrics
        _write_json(path, result, 2)
        print('TEST', name, 'macro_f1', metrics['macro_f1'], flush=True)
    result['complete'] = True
    _write_json(path, result, 2)

def run(args):
    if args.action=='existing':
        original = ROOT/'results/qc_hgt_input_abcd/protocol_2'/args.group/f'seed_{args.seed}'
        old, manifest = verify_original(original)
        ex, dc = manifest['experiment'], manifest['data_config']
        device = setup(args.seed, ex, dc)
        model, scaler, metadata = load_input_checkpoint(original/'best.pt', device)
        if metadata['experiment_fingerprint'] != old['experiment_fingerprint']:
            raise ValueError('Checkpoint identity mismatch')
        out = args.output/'protocol_2'/f'input_{args.group}'/f'seed_{args.seed}'
        out.mkdir(parents=True, exist_ok=False)
        _write_json(out/'provenance.json', {'original':str(original),'original_result':old,
                     'evaluation_sources':source_manifest(ROOT),'selected_candidate':'C'}, 2)
        evaluate_tests(model, scaler, ex, dc, args.seed, out, old['checkpoint_sha256'])
        return
    ex, dc = configured(args.kind, args.protocol, args.seed)
    device = setup(args.seed, ex, dc)
    datasets = build_tep_datasets_from_config(dc, args.seed, print_leakage_report=True)
    subsets = {s:_selected(datasets[s], s, ex) for s in ('train','val')}
    scaler = FixedVariableStandardizer.fit(subsets['train'], 1e-6)
    ex['models']['qc_hgt']['representation']['scaler_fingerprint'] = scaler.fingerprint
    graphs = {s:TEPGraphDataset(ds, ex['graph'], homogeneous=False, standardizer=scaler)
              for s,ds in subsets.items()}
    model = make_model(args.kind, ex, scaler)
    if args.action=='preflight':
        model.to(device).train()
        batch = next(iter(_loader(graphs['train'], 'train', args.seed, ex))).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        logits, joint, _ = forward_graph_batch(model, batch)
        loss = joint if joint is not None else nn.functional.cross_entropy(logits, batch.y.reshape(-1))
        if not torch.isfinite(loss): raise ValueError('Nonfinite preflight loss')
        loss.backward()
        if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            raise ValueError('Nonfinite gradients')
        optimizer.step()
        model.eval()
        with torch.no_grad():
            expected = forward_graph_batch(model,batch)[0]
            restored = make_model(args.kind, ex, scaler).to(device).eval()
            restored.load_state_dict(model.state_dict())
            torch.testing.assert_close(forward_graph_batch(restored,batch)[0], expected, rtol=0,atol=0)
        if args.kind.endswith('_id'):
            x=extended_x_dict(batch);x['__scaler_fingerprint__']=['wrong']
            try: model(x,batch.edge_index_dict)
            except ValueError: pass
            else: raise AssertionError('Scaler mismatch not rejected')
        print('PREFLIGHT PASS',args.kind,'batch',logits.shape[0], 'loss',float(loss),flush=True)
        return
    out=args.output/args.protocol/args.kind/f'seed_{args.seed}'
    out.mkdir(parents=True,exist_ok=False)
    identity={'kind':args.kind,'protocol':args.protocol,'seed':args.seed,'experiment':ex,'data_config':dc,
              'scaler':scaler.to_dict(),'sources':source_manifest(ROOT),
              'selections':{s:selection_manifest(ds) for s,ds in subsets.items()},
              'observations':{s:observation_fingerprint(ds) for s,ds in subsets.items()},
              'environment':{'python':platform.python_version(),'torch':str(torch.__version__),
                             'gpu':torch.cuda.get_device_name()}}
    identity['experiment_fingerprint']=fingerprint(identity)
    _write_json(out/'manifest.json',identity,2)
    _write_json(out/'scaler.json',scaler.to_dict(),2)
    logger=create_logger(f'paper.{args.protocol}.{args.kind}.{args.seed}',out/'training.log','INFO')
    start=time.perf_counter()
    result={'complete':False,'scope':'training_validation','kind':args.kind,'seed':args.seed,
            'protocol':args.protocol,'experiment_fingerprint':identity['experiment_fingerprint'],
            'num_parameters':sum(p.numel() for p in model.parameters())}
    _write_json(out/'result.json',result,2)
    trained=fit(model,_loader(graphs['train'],'train',args.seed,ex),_loader(graphs['val'],'val',args.seed,ex),
                device,21,ex,out/'best.pt',logger,checkpoint_metadata=identity)
    result.update(complete=True,validation=trained['best_validation'],best_epoch=trained['best_epoch'],
                  actual_epochs=len(trained['history']),training_seconds_including_validation=time.perf_counter()-start,
                  checkpoint_sha256=_checkpoint_hash(out/'best.pt'))
    _write_json(out/'history.json',{'epochs':trained['history']},2)
    _write_json(out/'result.json',result,2)
    evaluate_tests(model,scaler,ex,dc,args.seed,out,result['checkpoint_sha256'])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['existing','train','preflight'])
    parser.add_argument('--group',choices=list('ABCD'),default='C')
    parser.add_argument('--kind',choices=KINDS,default='qc_full')
    parser.add_argument('--protocol',choices=['protocol_1','protocol_2'],default='protocol_2')
    parser.add_argument('--seed',type=int,choices=range(5),default=0)
    parser.add_argument('--output',type=Path,default=ROOT/'results/paper_revision_20261115')
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if args.execute:run(args)
    else:print(json.dumps(vars(args),default=str))
