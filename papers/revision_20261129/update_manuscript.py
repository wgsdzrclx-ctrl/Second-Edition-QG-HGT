"""Extend the November 20 manuscript from immutable five-seed test records."""
from pathlib import Path
import csv
import hashlib
import json
import re
import shutil
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
OLD = ROOT / 'papers/revision_20261120'
BASE = ROOT / 'results/paper_revision_20261115'
EXT = ROOT / 'results/recent_comparison_20261128'
P1 = ['cnn', 'gcn_id', 'hgt_id', 'gnn_tam', 'lgf_mltg', 'qc_full']
P2 = ['hgt_id', 'gnn_tam', 'lgf_mltg', 'qc_none', 'qc_quality', 'qc_consistency', 'input_C']
LABEL = {'cnn': 'CNN', 'gcn_id': 'GCN + fixed scale/ID', 'hgt_id': 'Native HGT + fixed scale/ID',
         'gnn_tam': 'GNN-TAM-adapted [11]', 'lgf_mltg': 'LGF-MLTG-adapted [12]',
         'qc_full': 'Full QC-HGT (C input)', 'input_C': 'Full QC-HGT (C input)',
         'qc_none': 'QC backbone, no modules', 'qc_quality': 'QC backbone + Quality only',
         'qc_consistency': 'QC backbone + Consistency only'}
SC = ['clean', 'protocol_group=known', 'protocol_group=unseen_combination']
P2COLS = ['Clean', 'Seen Degradation', 'Unseen Combination']
METRICS = ['macro_f1', 'accuracy', 'far', 'ece', 'nll']
records, provenance = {}, {}
for base in (BASE, EXT):
    for path in sorted(base.glob('*/*/seed_*/test_result.json')):
        r = json.loads(path.read_text())
        assert r['complete'] and set(r['evaluations']) == set(r['expected_scenarios'])
        protocol, kind, _ = path.relative_to(base).parts[:3]
        records[protocol, kind, r['seed']] = r
        provenance[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
assert len(records) == 80

def stats(values):
    return {'mean': st.mean(values), 'std_ddof1': st.stdev(values), 'seeds': values}

def values(protocol, kind, scenario, metric):
    return [records[protocol, kind, s]['evaluations'][scenario][metric] for s in range(5)]

def cell(values):
    return f'{st.mean(values):.4f} ± {st.stdev(values):.4f}'

def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(row) + ' |' for row in rows])

p1 = {}
for kind in P1:
    p1[kind] = {}
    for metric in METRICS:
        groups = {}
        for prefix in ('gaussian_noise', 'random_missing', 'continuous_missing', 'drift', 'time_shift'):
            groups[prefix] = []
            for seed in range(5):
                entries = [m[metric] for name, m in records['protocol_1', kind, seed]['evaluations'].items()
                           if name.startswith(prefix + '=')]
                assert len(entries) == 4
                groups[prefix].append(st.mean(entries))
        p1[kind][metric] = {'Clean': values('protocol_1', kind, 'clean', metric),
                           'Noise': groups['gaussian_noise'],
                           'Missing': [st.mean(v) for v in zip(groups['random_missing'], groups['continuous_missing'])],
                           'Drift': groups['drift'], 'Time Shift': groups['time_shift'],
                           'Avg. Robustness': [st.mean(v) for v in zip(*groups.values())]}
p2 = {k: {m: {col: values('protocol_2', k, sc, m) for col, sc in zip(P2COLS, SC)}
          for m in METRICS} for k in P2}
cols = list(p1['cnn']['macro_f1'])

def comparison_table(data, models, metric, columns):
    winners = {col: max(st.mean(data[k][metric][col]) for k in models) for col in columns}
    rows = []
    for kind in models:
        row = [LABEL[kind]]
        for col in columns:
            v = data[kind][metric][col]
            score = cell(v)
            row.append('**' + score + '**' if st.mean(v) == winners[col] else score)
        rows.append(row)
    return table(['Model'] + columns, rows)

cost = {}
for kind in P1:
    base = EXT if kind in ('gnn_tam', 'lgf_mltg') else BASE
    runs = [json.loads((base / 'protocol_1' / kind / f'seed_{s}/result.json').read_text()) for s in range(5)]
    assert all(r['complete'] for r in runs)
    assert len({r['num_parameters'] for r in runs}) == 1
    cost[kind] = {'parameters': runs[0]['num_parameters'],
                  'mean_training_validation_hours': st.mean(r['training_seconds_including_validation'] for r in runs) / 3600,
                  'actual_epochs': [r['actual_epochs'] for r in runs]}
summary = {'source_test_sha256': provenance, 'p1': {k: {m: {c: stats(v) for c, v in row.items()}
           for m, row in metrics.items()} for k, metrics in p1.items()},
           'p2': {k: {m: {c: stats(v) for c, v in row.items()} for m, row in metrics.items()}
                  for k, metrics in p2.items()}, 'p1_cost': cost,
           'retained_input_study': 'papers/revision_20261120/verified_tables.json'}
(OUT / 'verified_tables.json').write_text(json.dumps(summary, indent=2) + '\n')
with (OUT / 'verified_tables.csv').open('w', newline='') as handle:
    writer = csv.writer(handle)
    writer.writerow(['protocol', 'model', 'metric', 'condition', 'n', 'mean', 'sample_sd'])
    for protocol, data in [('P1', p1), ('P2', p2)]:
        for kind, metrics in data.items():
            for metric, row in metrics.items():
                for condition, v in row.items():
                    writer.writerow([protocol, kind, metric, condition, 5, st.mean(v), st.stdev(v)])

text = (OLD / 'manuscript.md').read_text()
def replace_once(old, new):
    global text
    assert text.count(old) == 1, old[:100]
    text = text.replace(old, new, 1)

def replace_table(number, new):
    global text
    start = text.index('\n| ', text.index('**Table ' + number + '.')) + 1
    end = text.index('\n\n', start)
    text = text[:start] + new + text[end:]

replace_once('*Updated review draft, 20 November 2026. The planned 60 evaluation tasks, including 40 new training runs, are complete. Tables I and II report the new five-seed held-out results; the historical November 16 draft is retained separately. This is not final camera-ready formatting.*',
             '*Updated review draft, 29 November 2026. The original 60 evaluation tasks and 20 additional external-model training/testing tasks are complete. Tables I and II now include adapted GNN-TAM and LGF-MLTG comparisons. Earlier drafts are retained separately. This is not final camera-ready formatting.*')
replace_once('the highest means among the evaluated CNN, GCN, HGT, and QC-HGT configurations.',
             'exceeding the CNN, GCN, HGT, and adapted GNN-TAM means, but below adapted LGF-MLTG on clean Macro-F1 (0.7567 ± 0.0113) and average robustness (0.7366 ± 0.0128).')
replace_once('The latter improves over a contemporaneous original-input control (0.4444 ± 0.0208).',
             'The unseen-combination mean exceeds adapted LGF-MLTG (0.7563 ± 0.0177) by 1.85 percentage points and a contemporaneous original-input control (0.4444 ± 0.0208).')
replace_once('rather than deployment readiness or superiority to untested recent methods.',
             'with protocol-dependent rankings rather than uniform superiority or deployment readiness. External models use adapted training protocols; LGF-MLTG is a paper-based implementation rather than an author-verified reproduction.')
replace_once('The full configuration has the highest reported mean Macro-F1, but this does not establish independent benefits from each branch or statistical significance.',
             'The full configuration has the highest reported P2 mean Macro-F1, whereas adapted LGF-MLTG leads P1 average robustness. Neither finding establishes independent benefits from each QC branch or statistical significance.')
replace_once('### B. Completed held-out comparisons and module ablations', '''### B. Completed held-out comparisons and module ablations

Two external graph methods extend the comparison: GNN-TAM [11], using the authors' published code, and LGF-MLTG [12], using an independent implementation of the paper. Both receive the 52-variable, 30-step temporal window with the exact training-only scaler used by QC-HGT, and missing observations are filled with standardized zero. They do not use QC quality targets, process-unit nodes, or the fixed process edges. Their train/validation windows, clean observation fingerprints, scaler parameters, and per-scenario test-window selections match the corresponding QC-HGT run. These are comparisons of complete systems with different encoders, not architecture-only ablations.

The GNN-TAM code is pinned to AIRI-Institute/gnn-tam commit ddbe6af03b69677a8bf7084895dbdadeaa22cb57 (MIT license). We retain its directed learned adjacency, one GNN module, hidden width 1024, alpha 0.1, node BatchNorm, min-pooling skip readout, no top-k restriction, and zero additional nodes. Its output head and window size follow this benchmark; the shared AdamW/early-stopping protocol replaces the original training script's optimizer schedule and class weighting. Consequently, these results are not a reproduction of its published benchmark numbers.

LGF-MLTG combines a shared unidirectional LSTM, thresholded Pearson graph, two GraphSAGE layers, soft graph pooling, one post-pooling GraphSAGE layer, and a local/global fused classifier [12]. We use the paper's correlation threshold 0.5 and eight clusters. The following incompletely specified details are fixed implementation choices: LSTM/graph width 64, local MLP width 32, classifier width 128, no dropout, one 52-to-8 pooling stage, and auxiliary pooling weight 0.1. The pooling loss adds per-graph Frobenius link error divided by the squared node count to mean assignment entropy. GraphSAGE averages non-self neighbors using adjacency support; signed Pearson weights are retained in coarsening and link reconstruction. Correlations are computed after missing-value filling. We found no official implementation during preparation; all tables therefore label this method LGF-MLTG-adapted, a paper-based implementation not verified by its authors.

Both external models use the same five seeds, window caps, learning rate, optimizer, batch size, and early-stopping rule as the current experiments. Settings were frozen before their held-out evaluation; no external-model hyperparameter search was conducted. Their benchmark adaptation and unequal computation limit interpretation of both favorable and unfavorable comparisons.''')
replace_table('I', comparison_table(p1, P1, 'macro_f1', cols))
replace_once('Full QC-HGT has the highest mean in all six displayed aggregates.',
             'After adding the external models, adapted LGF-MLTG has the highest Macro-F1 mean in Clean, Noise, Missing, Drift, and Avg. Robustness; QC-HGT retains the highest Time Shift mean. LGF-MLTG exceeds QC-HGT by 0.25 percentage points on Clean, 9.48 points on Noise, and 2.06 points on Avg. Robustness. The clean difference is small relative to the seed variation; no statistical significance is asserted.')
replace_once('Its clean score exceeds identity-enhanced HGT by 1.76 percentage points and CNN by 17.26 points; its average robustness exceeds HGT by 1.65 points.',
             "QC-HGT's clean score exceeds identity-enhanced HGT by 1.76 percentage points and CNN by 17.26 points; its average robustness exceeds HGT by 1.65 points.")
replace_once('All graph rows use fixed-scale and identity-enhanced inputs.',
             'HGT and QC variants use fixed-scale statistics and identities; the external models use fixed-scale temporal windows. Only the QC-backbone rows are strict module ablations. Bold denotes the highest displayed mean.')
replace_table('II', comparison_table(p2, P2, 'macro_f1', P2COLS))
replace_once('The full model improves over native HGT by',
             'QC-HGT exceeds adapted LGF-MLTG by 1.49, 1.48, and 1.85 percentage points on P2 Clean, Seen Degradation, and Unseen Combination. These are descriptive five-seed mean differences under the adapted protocol. GNN-TAM-adapted has lower means in both protocols; the fixed budget, initialization sensitivity, and changes from its original training setup prevent an inference about the published method under its own benchmark. The full model improves over native HGT by')
# Expand the diagnostics rather than relabel Macro-F1 as accuracy.
diagnostic_rows = [[LABEL[kind], col] + [cell(p2[kind][metric][col]) for metric in ['accuracy', 'far', 'ece', 'nll']]
                   for kind in ['gnn_tam', 'lgf_mltg', 'input_C'] for col in P2COLS]
replace_once('**Table V. Full QC-HGT (C input) P2 test diagnostics, mean ± sample SD over five seeds.',
             '**Table V. QC-HGT and external-model P2 test diagnostics, mean ± sample SD over five seeds.')
replace_table('V', table(['Model', 'Test condition', 'Accuracy', 'Normal FAR', 'ECE', 'NLL'], diagnostic_rows))
replace_once('Its 76.73% FAR on unseen combinations remains a substantial limitation for monitoring applications.',
             'Its 76.73% FAR on unseen combinations remains a substantial limitation for monitoring applications. Adapted LGF-MLTG has P2 Accuracy 70.07%, 69.54%, and 69.25%, compared with QC-HGT 71.44%, 70.94%, and 70.97%. Its unseen FAR is 79.77%; neither system is ready for operational alarm use based on these results.')
replace_once('Full QC-HGT leads the aggregate comparisons, but not every individual severity.',
             'The expanded comparison includes both external adaptations and shows protocol- and severity-dependent rankings; P1 average robustness is highest for adapted LGF-MLTG.')
replace_table('VI', table(['P1 model', 'Parameters', 'Mean training + validation (h)', 'Epochs, seeds 0–4'],
                         [[LABEL[k], f"{cost[k]['parameters']:,}", f"{cost[k]['mean_training_validation_hours']:.3f}",
                           '/'.join(map(str, cost[k]['actual_epochs']))] for k in P1]))
replace_once('Inference latency and memory-normalized efficiency were not benchmarked.',
             f"Adapted GNN-TAM and LGF-MLTG require {cost['gnn_tam']['mean_training_validation_hours']:.3f} and {cost['lgf_mltg']['mean_training_validation_hours']:.3f} hours per P1 seed, respectively. On P1, QC-HGT therefore takes longer to train while having lower average-robustness Macro-F1 than adapted LGF-MLTG. Shared sample and epoch caps do not equate FLOPs, and no equal-compute tuning study was performed. Inference latency and memory-normalized efficiency were not benchmarked.")
replace_once('All 60 planned tasks completed, including held-out evaluation after each new training run.',
             'All original 60 tasks and 20 additional external-model tasks completed, for 80 training/testing or existing-checkpoint evaluation tasks in total. The external stage comprises 20 new training runs and 240 scenario evaluations and finished on 28 November 2026. Held-out evaluation followed every new training run.')
replace_once('The completed model matrix contains CNN, GCN, native HGT, and QC-HGT variants. It does not contain newly implemented recent external models. Accordingly, these results support comparisons within the evaluated matrix, not a state-of-the-art claim. Additional models would require matched classes, run splits, window construction, degradation conditions, and comparable tuning and training budgets.',
             'The completed matrix now includes CNN, GCN, native HGT, QC-HGT variants, GNN-TAM-adapted (2024), and LGF-MLTG-adapted (2026). Figure 4 compares their principal Macro-F1 endpoints. These results expand the evidence but do not establish state-of-the-art performance: only two external adaptations were evaluated, LGF-MLTG is not an official-code reproduction, and the ranking changes between P1 and P2.\n\n![External model test comparison](external_comparison.png)\n\n*Figure 4. QC-HGT and two external adaptations on P1 Clean / Avg. Robustness and P2 Clean / Seen / Unseen. Error bars show five-seed sample SD; neither panel reports statistical significance.*')
replace_once('### F. Limitations', '''### F. Accuracy comparison

Table VII complements the P1 Macro-F1 comparison with Accuracy. Under P1 clean testing, QC-HGT has Accuracy 0.6921 and adapted LGF-MLTG 0.6909, while their Macro-F1 ranking is reversed (0.7542 versus 0.7567). The selected class distribution makes these metrics non-interchangeable. Adapted LGF-MLTG has the higher P1 noise, drift, and average-robustness Accuracy, whereas QC-HGT has the higher clean, missingness, and time-shift means. P2 Accuracy is reported separately in Table V.

**Table VII. P1 held-out Accuracy, mean ± sample SD over five seeds. The aggregation rule is identical to Table I. Bold denotes the highest displayed mean.**

''' + comparison_table(p1, P1, 'accuracy', cols) + '\n\n### G. Limitations')
replace_once('CNN uses a different temporal representation and normalization.',
             'CNN uses a different temporal representation and normalization; the two external models use full fixed-scale temporal windows. GNN-TAM uses the shared optimizer and loss rather than its original training schedule and class weighting. LGF-MLTG includes declared implementation choices where its paper is incomplete. There was no comparable validation-search budget across architectures, so neither adaptation estimates each published model\'s best attainable performance.')
replace_once('the highest aggregate means among the evaluated models.',
             'below adapted LGF-MLTG on both endpoints (0.7567 ± 0.0113 and 0.7366 ± 0.0128).')
replace_once('Comparisons with recent external models and practical safety-risk validation require additional evidence.',
             'QC-HGT exceeds adapted LGF-MLTG by 1.48–1.85 percentage points in P2 Macro-F1, but LGF-MLTG leads P1 average robustness and trains faster under this implementation. The conclusions are therefore conditional on protocol and adaptation. Broader author-verified comparisons and practical safety-risk validation remain necessary.')
text += '''

[11] A. Kovalenko, V. Pozdnyakov, and I. Makarov, “Graph neural networks with trainable adjacency matrices for fault diagnosis on multivariate sensor data,” IEEE Access, vol. 12, pp. 152860–152872, 2024. [doi: 10.1109/ACCESS.2024.3481331](https://doi.org/10.1109/ACCESS.2024.3481331). [Official code](https://github.com/AIRI-Institute/gnn-tam/tree/ddbe6af03b69677a8bf7084895dbdadeaa22cb57).

[12] B. Aryal, G. Modekwe, and Q. Lu, “Multi-Level Temporal Graph Networks with Local-Global Fusion for Industrial Fault Diagnosis,” arXiv:2604.18765v1, 2026. [Versioned preprint](https://arxiv.org/html/2604.18765v1).
'''
(OUT / 'manuscript.md').write_text(text)
for name in ['input_validation.png', 'class_validation.png']:
    shutil.copy2(OLD / name, OUT / name)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
colors = dict(zip(P1, ['#777777', '#3d8f82', '#cf8238', '#a78abf', '#a82839', '#285aa1']))
short = {'cnn': 'CNN', 'gcn_id': 'GCN + IDs', 'hgt_id': 'HGT + IDs', 'gnn_tam': 'GNN-TAM-adapted',
         'lgf_mltg': 'LGF-MLTG-adapted', 'qc_full': 'QC-HGT'}
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), layout='constrained')
for ax, prefix, title in zip(axes, ['gaussian_noise', 'drift'], ['(a) Gaussian noise', '(b) Drift']):
    names = sorted([n for n in records['protocol_1', 'qc_full', 0]['evaluations'] if n.startswith(prefix + '=')],
                   key=lambda n: float(n.split('=')[1]))
    for kind, marker in zip(P1, ['s', '^', 'D', 'v', 'P', 'o']):
        v = [values('protocol_1', kind, n, 'macro_f1') for n in names]
        ax.errorbar(range(4), [st.mean(x) for x in v], yerr=[st.stdev(x) for x in v],
                    label=short[kind], color=colors[kind], marker=marker, capsize=3, linewidth=1.3)
    ax.set_xticks(range(4), [n.split('=')[1] for n in names])
    ax.set_ylim(.1, .85); ax.set_title(title); ax.set_xlabel('Degradation strength'); ax.grid(alpha=.2)
axes[0].set_ylabel('Test Macro-F1'); axes[1].legend(fontsize=7, loc='lower left', ncol=2)
fig.savefig(OUT / 'test_robustness.png', dpi=220); plt.close(fig)
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), layout='constrained')
for ax, data, columns, models, title in [
    (axes[0], p1, ['Clean', 'Avg. Robustness'], ['gnn_tam', 'lgf_mltg', 'qc_full'], '(a) P1: clean training'),
    (axes[1], p2, P2COLS, ['gnn_tam', 'lgf_mltg', 'input_C'], '(b) P2: mixed-degradation training')]:
    for i, kind in enumerate(models):
        key = 'qc_full' if kind == 'input_C' else kind
        v = [data[kind]['macro_f1'][col] for col in columns]
        ax.bar([x + (i-1)*.25 for x in range(len(columns))], [st.mean(x) for x in v], width=.24,
               yerr=[st.stdev(x) for x in v], capsize=3, color=colors[key], label=short[key])
    ax.set_xticks(range(len(columns)), columns if len(columns)==2 else ['Clean', 'Seen', 'Unseen'])
    ax.set_ylim(0, .9); ax.set_title(title); ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
axes[0].set_ylabel('Test Macro-F1')
fig.legend(*axes[1].get_legend_handles_labels(), loc='outside upper center', ncol=3, fontsize=8)
fig.savefig(OUT / 'external_comparison.png', dpi=220); plt.close(fig)
print('Generated manuscript, tables and figures from', len(records), 'completed test records')
