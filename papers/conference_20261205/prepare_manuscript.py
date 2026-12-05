"""Revise the December 2 paper using unchanged November 29 measurements."""
from pathlib import Path
import re,json,hashlib,shutil,statistics as st
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
OLD=OUT.parent/'conference_20261202'
def replace_paragraph(text,start,new):
 pattern=r'^'+re.escape(start)+r'[^\n]*'
 text,n=re.subn(pattern,lambda _:new,text,flags=re.M)
 assert n==1,(start,n)
 return text
main=(OLD/'manuscript.md').read_text()
replacements={
'Graph-based fault diagnosis':'''Graph-based fault diagnosis combines measurements through process connections, but degraded observations can make the resulting messages unreliable. An attention weight alone does not distinguish poor measurement quality from conflicting evidence between connected variables. We propose QC-HGT, a heterogeneous graph model that represents these factors separately. One branch estimates sensor reliability from observable descriptors; a second learns relation compatibility from edge pairs constructed without fault labels. Both signals adjust graph attention, while fixed training-set scaling and physical identities preserve the meaning of the inputs. We evaluate QC-HGT on the 21-class Tennessee Eastman Process benchmark with five seeds under clean-training and mixed-degradation-training protocols. Under mixed training, the model achieves Macro-F1 of 0.7748 ± 0.0108 on unseen degradation combinations, exceeding native HGT by 3.32 percentage points. Same-backbone ablations isolate a 1.34-point gain from the joint modules, alongside a larger gain from the input representation. These results support the full configuration under the evaluated degradations and distinguish the contributions of input design and message modulation.''',
'Missing-feature learning':'''Missing-feature learning [4] and statistical process monitoring [5] address aspects of imperfect process data. Graph convolution [6], graph attention [7], relational convolution [8], and heterogeneous graph transformers [9] provide ways to encode interactions and relation types. On the Tennessee Eastman Process (TEP) benchmark [10], GNN-TAM learns sensor adjacency matrices for fault diagnosis [11]. This line of work motivates a complementary question: how should a classifier distinguish the quality of a measurement from its compatibility with other evidence?''',
'- We evaluate the method':'''- We evaluate the method under two degradation protocols with five seeds, same-backbone module ablations, input controls, and baseline comparisons. The experiments distinguish representation gains from joint-module gains and examine robustness across degradation types and strengths.''',
'GCN and native HGT use':'''GCN and native HGT use fixed-scale statistics and physical IDs. CNN retains temporal input with within-window normalization. GNN-TAM-adapted uses the pinned official architecture and receives the same training-only scaler and selected temporal windows as QC-HGT. Its encoder differs, and the shared optimizer and budget replace its original training choices. These are complete-system comparisons; equal window and epoch caps do not imply equal computation. Supplementary Sections I–II provide implementation details and data-matching checks.''',
'QC-HGT reaches P1':'''QC-HGT reaches P1 clean Macro-F1 of 0.7542 and average robustness of 0.7161 (Table I), improving over native HGT by 1.76 and 1.65 percentage points. Figure 1 shows how performance changes with degradation strength. At noise strength 0.4, CNN scores 0.5716 versus 0.5084 for QC-HGT; at drift strength 0.01, native HGT scores 0.6420 versus 0.6309. Thus aggregate robustness gains can coexist with lower performance under particular severe degradations.''',
'Under P2 (Table II)':'''Under P2 (Table II), QC-HGT reaches Macro-F1 of 0.7804, 0.7729, and 0.7748 on Clean, Seen Degradation, and Unseen Combination. The corresponding gains over native HGT are 3.09, 3.22, and 3.32 percentage points. The lower GNN-TAM-adapted means describe its performance under the shared training budget; they do not establish its best attainable performance.''',
'QC-HGT separates observation':'''QC-HGT separates observation quality from relation compatibility and combines both signals in heterogeneous process-graph attention. Five-seed TEP experiments show gains over native HGT in P1 clean performance and average robustness, together with a 3.32-point Macro-F1 gain on unseen degradation combinations under P2. Controlled comparisons associate the larger gains with the input representation and a smaller 1.34–1.39-point increment with the joint modules. The individual branches do not improve the no-module mean, and performance varies with degradation severity. Further work should test whether reliability estimates distinguish affected sensors and improve normal-condition alarm decisions across broader operating conditions.'''
}
for a,b in replacements.items():main=replace_paragraph(main,a,b)
start=main.index('### D. Prediction Quality')
end=main.index('## IV. Conclusions')
main=main[:start]+'''### D. Interpretation and Scope

Supplementary Table S3 reports Accuracy, false-alarm rate, and calibration diagnostics; Table S4 reports P1 Accuracy. QC-HGT's normal-condition false-alarm rate remains high, so improved Macro-F1 alone does not establish reliable alarm decisions. Mean predicted sensor reliability stays near 0.993 across P2 conditions; discrimination between affected and unaffected sensors remains to be tested. The evaluation covers one simulated process, synthetic degradations, and a fixed training budget. These conditions define the scope of the reported comparisons.

'''+main[end:]
main=re.sub(r'^\[12\].*\n?', '',main,flags=re.M)
supp=(OLD/'supplementary.md').read_text()
replacements={
'This supplement contains':'''This supplement provides implementation details, input-selection diagnostics, and additional classification results. Experimental values come from the 29 November 2026 review. Reference numbers follow the main paper.''',
'LGF-MLTG-adapted combines':'',
'Both external models receive':'''GNN-TAM-adapted receives 52-variable, 30-step windows with the exact QC-HGT training scaler; missing values are filled with standardized zero. It uses neither QC quality targets nor the fixed process-unit graph. Its windows, clean-observation fingerprints, scaler parameters, and per-scenario test selections match the corresponding QC-HGT runs. Settings were frozen before testing, without an additional hyperparameter search. Comparisons therefore concern the specified complete-system configurations.''',
'The evaluation contains':'''The experiments retained here comprise 70 training/testing or existing-checkpoint evaluation tasks: 20 existing A/B/C/D checkpoints tested under P2, 15 new P2 module runs, 20 native-model P1 runs, five P2 native-HGT runs, and ten GNN-TAM runs. The existing five C checkpoints supply the full-model P2 row. GNN-TAM contributes 120 test-scenario evaluations. An interrupted P2 native-HGT seed 2 was rerun from initialization using the unchanged configuration. Saved evidence includes selected windows, configuration/source fingerprints, scalers, best checkpoints, and predictions. These retained experiments are drawn from the previously audited November evaluation; this revision introduces no new training runs.''',
"QC-HGT's clean Accuracy":'''QC-HGT's clean Accuracy is 71.44%, whereas its clean Macro-F1 is 78.04%. On unseen combinations, its Accuracy is 70.97% and FAR is 76.73%. The latter measures normal windows classified as faults and remains a practical limitation despite improvements in overall class discrimination.''',
'Under P1 clean testing':'''Under P1 clean testing, QC-HGT has Accuracy 0.6921 and native HGT 0.6784. Their average robustness Accuracy is 0.6592 and 0.6475, respectively. At noise strength 0.4, CNN Macro-F1 is 0.5716 versus QC-HGT 0.5084; at drift strength 0.01, native HGT scores 0.6420 versus QC-HGT 0.6309. These reversals qualify aggregate robustness comparisons.'''
}
for a,b in replacements.items():supp=replace_paragraph(supp,a,b)
supp=supp[:supp.index('![External model test comparison]')].rstrip()+'\n'
def clean_tables(text):
 text='\n'.join(line for line in text.splitlines() if not (line.startswith('|') and 'LGF-MLTG' in line))+'\n'
 # Recompute emphasis only for tables whose caption specifies highest mean.
 pattern=r'(\*\*Table [^\n]*highest displayed mean[^\n]*\*\*\n\n)(\|.*(?:\n\|.*)*)'
 def bold(m):
  rows=[r.replace('**','').split('|')[1:-1] for r in m[2].splitlines()]
  for j in range(1,len(rows[0])):
   vals=[float(r[j].strip().split('±')[0]) for r in rows[2:]];best=max(vals)
   for r,v in zip(rows[2:],vals):
    if v==best:r[j]=' **'+r[j].strip()+'** '
  return m[1]+'\n'.join('|'+ '|'.join(r)+'|' for r in rows)
 return re.sub(pattern,bold,text)
for name,text in [('manuscript',main),('supplementary',supp)]:
 text=clean_tables(text)
 assert not re.search(r'LGF|MLTG|\[12\]',text)
 (OUT/(name+'.md')).write_text(text.strip()+'\n')
for name in ['input_validation.png','class_validation.png']:
 for dest in [OUT/name,OUT/'latex/figures'/name]:shutil.copy2(OLD/name,dest)
# Redraw only the retained curves from original test records.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
models=['cnn','gcn_id','hgt_id','gnn_tam','qc_full']
labels=['CNN','GCN + IDs','HGT + IDs','GNN-TAM-adapted','QC-HGT']
colors=['#777777','#3d8f82','#cf8238','#a78abf','#285aa1']
records={};provenance={}
for kind in models:
 base=ROOT/'results'/('recent_comparison_20261128' if kind=='gnn_tam' else 'paper_revision_20261115')
 for seed in range(5):
  p=base/'protocol_1'/kind/f'seed_{seed}'/'test_result.json'
  records[kind,seed]=json.loads(p.read_text())
  provenance[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
fig,axes=plt.subplots(1,2,figsize=(9.2,4),layout='constrained');data={}
for ax,prefix,title in zip(axes,['gaussian_noise','drift'],['(a) Gaussian noise','(b) Drift']):
 names=sorted([n for n in records['qc_full',0]['evaluations'] if n.startswith(prefix+'=')],key=lambda n:float(n.split('=')[1]))
 for kind,label,color,marker in zip(models,labels,colors,['s','^','D','v','o']):
  v=[[records[kind,seed]['evaluations'][n]['macro_f1'] for seed in range(5)] for n in names]
  data.setdefault(kind,{ }).update(dict(zip(names,v)))
  ax.errorbar(range(4),[st.mean(x) for x in v],yerr=[st.stdev(x) for x in v],label=label,color=color,marker=marker,capsize=3,linewidth=1.3)
 ax.set_xticks(range(4),[n.split('=')[1] for n in names]);ax.set_ylim(.1,.85);ax.set_title(title);ax.set_xlabel('Degradation strength');ax.grid(alpha=.2)
axes[0].set_ylabel('Test Macro-F1');axes[1].legend(fontsize=7,loc='lower left',ncol=2)
fig.savefig(OUT/'test_robustness.png',dpi=220);plt.close(fig)
shutil.copy2(OUT/'test_robustness.png',OUT/'latex/figures/test_robustness.png')
(OUT/'evidence/robustness_plot_data.json').write_text(json.dumps(data,indent=2)+'\n')
(OUT/'evidence/robustness_source_sha256.json').write_text(json.dumps(provenance,indent=2)+'\n')
manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for d in ['revision_20261129','conference_20261202'] for p in (OUT.parent/d).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
(OUT/'evidence/preserved_versions_sha256.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Prepared revised paper, supplement, and five-model robustness figure.')
