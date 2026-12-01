"""Prepare the English conference manuscript from the frozen 29 November draft.

Only editorial and mathematical presentation changes are made. Tables and
figure assets are carried forward exactly; original files are never written.
"""
from pathlib import Path
import hashlib
import json
import re
import shutil

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / 'revision_20261129'
s = (SOURCE / 'manuscript.md').read_text()

def section(start, end, replacement):
    global s
    a, b = s.index(start), s.index(end)
    s = s[:a] + replacement.strip() + '\n\n' + s[b:]

s = re.sub(r'\*Updated review draft, 29 November 2026\..*?\*\n\n', '', s)
section('## Abstract', '**Index terms:', r'''
## Abstract

Degraded process measurements can propagate unreliable or conflicting information through graph-based fault classifiers. We investigate quality- and consistency-aware heterogeneous graph learning (QC-HGT) on the 21-class Tennessee Eastman Process extended500 benchmark. The model combines a process graph, training-set standardization, fixed physical identities, and separately supervised reliability and relation-consistency branches. Their outputs adjust attention using observable inputs at inference. Five-seed evaluations distinguish input-representation gains from module contributions under clean training (P1) and mixed-degradation training (P2). In P1, QC-HGT achieves clean Macro-F1 of 0.7542 ± 0.0276 and average robustness of 0.7161 ± 0.0254; adapted LGF-MLTG achieves higher means of 0.7567 ± 0.0113 and 0.7366 ± 0.0128. In P2, QC-HGT achieves 0.7804 ± 0.0112, 0.7729 ± 0.0143, and 0.7748 ± 0.0108 on clean observations, seen degradations, and unseen combinations, respectively. The unseen-combination mean exceeds adapted LGF-MLTG by 1.85 percentage points. Same-backbone ablations attribute only 1.34–1.39 points to the full pair of modules; neither module alone improves the no-module mean. The much larger improvement over the original input therefore principally concerns representation. External methods are evaluated under adapted protocols, and LGF-MLTG is a paper-based implementation without author verification. High normal-condition false-alarm rates, substantial training cost, and protocol-dependent rankings limit the findings to classification under the evaluated budget and synthetic degradations; they do not establish statistical significance or deployment readiness.
''')
section('## I. Introduction', '## II. Method', r'''
## I. Introduction

Chemical process measurements reflect interactions among material flows, control actions, and connected equipment [1]. Process-topology graph models expose these dependencies to fault classifiers by linking measurements through their physical context [2], [3]. For safety-related monitoring, however, the measurements themselves may be degraded. Noise, drift, missing observations, and temporal misalignment can affect both local representations and messages propagated to neighboring nodes.

A low attention weight does not by itself distinguish unreliable observations from incompatible evidence between connected variables. These are separate modeling questions: one concerns the quality of a node's observations, whereas the other concerns the compatibility of a directed relation. Graph learning with missing features [4], statistical process monitoring [5], and graph neural architectures provide complementary foundations. Graph convolution [6], graph attention [7], relational graph convolution [8], and heterogeneous graph transformers [9] encode different aspects of connectivity and relation structure.

We study a quality- and consistency-aware heterogeneous graph model (QC-HGT) that combines a fixed process graph with separately supervised reliability and relation-consistency branches. Both branches use observable inputs at inference, without access to injected degradation parameters or fault labels. A fixed training-set transformation and learned physical-variable and process-unit identities preserve information in the node representation before message passing.

The evaluation separates three questions. First, does the input representation preserve useful fault information? Second, do the reliability and consistency mechanisms improve classification beyond the same backbone and input representation? Third, do the resulting configurations generalize to held-out degradation conditions? A validation-only representation study selects candidate C before held-out testing. Clean-training (P1) and mixed-degradation-training (P2) experiments then compare complete systems and controlled module ablations, including adapted GNN-TAM [11] and LGF-MLTG [12].

The contributions are threefold:

- A heterogeneous process representation combines six directed relation types with fixed training-set scaling and physical identities, with controls that quantify the effect of the input choices.
- Observable-input reliability and relation-consistency branches jointly adjust relation-aware attention; same-backbone ablations distinguish their joint contribution from representation and backbone differences.
- Five-seed evaluations report held-out Macro-F1, Accuracy, false alarms, calibration diagnostics, and training cost under two degradation protocols, with explicit adaptation limits for the external methods.

The results support a conditional conclusion. The full configuration has the highest reported P2 mean Macro-F1, whereas adapted LGF-MLTG leads P1 average robustness. Neither standalone QC branch improves the no-module mean. Consequently, the evidence does not establish independent benefits from both branches, uniform superiority, or statistical significance.
''')
s = s.replace('## II. Method', '## II. Proposed Method')
s = s.replace('### A. Window graphs and classification', '### A. Problem Formulation and Process Graph')
s = s.replace('### B. Original and enhanced input representations', '### B. Input Representation and Physical Identities')
s = s.replace('### C. Quality estimation', '### C. Observable-Input Quality Estimation')
s = s.replace('### D. Relation-conditioned consistency and attention', '### D. Relation-Conditioned Consistency and Attention')
s = s.replace('### E. Readout and learning objective', '### E. Graph Readout and Joint Learning')
s = s.replace('The classifier maps a window graph G = (V, E, X, R) to 21 class probabilities.', r'''For a window ending at time $t$, the graph $G_t$ contains nodes $V$, directed edges $E$, window observations $X_t$, and relation types $R$. With trainable parameters $\theta$, classification is expressed as

$$
G_t=(V,E,X_t,R), \qquad \mathbf{p}_t=f_\theta(G_t)\in\mathbb{R}^{21}.
$$''')
s = s.replace('**x′(j,t) = [x(j,t) − μ(j,train)] / max[σ(j,train), 10⁻⁶].**', r'''$$
x'_{j,t}=\frac{x_{j,t}-\mu_{j,\mathrm{train}}}{\max(\sigma_{j,\mathrm{train}},10^{-6})}.
$$''')
s = s.replace('The four weights are 0.25; normalization limits are 0.4, 0.4, 0.01, and eight, respectively.', r'''The four weights are 0.25; normalization limits are 0.4, 0.4, 0.01, and eight, respectively. Writing the clipped normalized penalties as $\bar n_j$, $\bar m_j$, $\bar d_j$, and $\bar\delta_j$, the target is

$$
q_j^*=\operatorname{clip}_{[0,1]}\!\left[1-\tfrac14(\bar n_j+\bar m_j+\bar d_j+\bar\delta_j)\right].
$$''')
s = s.replace('Predicted reliability is not a sensor-health measurement, and injected degradation parameters are not inference inputs.', r'''For descriptor vector $\mathbf{a}_j$ and Sensor set $S$, the estimator and loss are

$$
\begin{aligned}
r_j&=\operatorname{sigmoid}\!\left(\operatorname{MLP}_q(\operatorname{LayerNorm}(\mathbf{a}_j))\right),\\
\mathcal{L}_q&=\frac{1}{|S|}\sum_{j\in S}(r_j-q_j^*)^2,\qquad |S|=41.
\end{aligned}
$$

Predicted reliability is not a sensor-health measurement, and injected degradation parameters are not inference inputs.''')
s = s.replace('Its logit uses the projected source, projected target, relation embedding, and absolute source–target difference; sigmoid gives compatibility c.', r'''For source $j$, target $i$, and relation $\rho$, projected embeddings $\mathbf{h}_j^\rho$ and $\mathbf{h}_i^\rho$ and relation embedding $\mathbf{e}_\rho$ define

$$
\begin{aligned}
\ell_{ij}^{\rho}&=\operatorname{MLP}_c\!\left([\mathbf{h}_j^\rho,\mathbf{h}_i^\rho,\mathbf{e}_\rho,|\mathbf{h}_j^\rho-\mathbf{h}_i^\rho|]\right),\\
c_{ij}^{\rho}&=\operatorname{sigmoid}(\ell_{ij}^{\rho}).
\end{aligned}
$$

Here $c_{ij}^{\rho}$ is the learned compatibility.''')
s = s.replace('**ẽ(i,j,r) = e(i,j,r) + λ(r) log[r(j) + 10⁻⁸] + γ(r)c(i,j).**', r'''$$
\widetilde e_{ij}^{\rho}=e_{ij}^{\rho}+\lambda_\rho\log(r_j+10^{-8})+\gamma_\rho c_{ij}^{\rho}.
$$''')
s = s.replace('Softmax is taken over incoming neighbors for each target and relation.', r'''For the incoming neighbors $\mathcal{N}_\rho(i)$ of target $i$ under relation $\rho$, attention is normalized as

$$
\alpha_{ij}^{\rho}=\frac{\exp(\widetilde e_{ij}^{\rho})}{\sum_{k\in\mathcal{N}_\rho(i)}\exp(\widetilde e_{ik}^{\rho})}.
$$''')
s = s.replace('**L = Lcls + 0.5 Lq + 0.2 Lc.**', r'''$$
\mathcal{L}=\mathcal{L}_{\mathrm{cls}}+0.5\mathcal{L}_q+0.2\mathcal{L}_c.
$$''')
s = s.replace('## III. Experiments', '## III. Experiments and Discussion')
for a,b in {
'### A. Dataset, protocols, and reproducibility':'### A. Dataset, Evaluation Protocols, and Reproducibility',
'### B. Completed held-out comparisons and module ablations':'### B. Baselines, Adaptations, and Controlled Comparisons',
'### C. Five-seed input-representation study':'### C. Validation-Based Input Selection',
'### D. Held-out input gains, accuracy, and false alarms':'### D. Held-Out Input Gains and Diagnostic Analysis',
'### E. Computational cost and completed evaluation scope':'### E. Computational Cost and Evaluation Scope',
'### F. Accuracy comparison':'### F. Accuracy Comparison',
'### G. Limitations':'### G. Limitations',
'Table I reports the current P1 tests.':'Table I reports the P1 held-out comparisons.',
'After adding the external models, adapted LGF-MLTG':'Among the evaluated configurations, adapted LGF-MLTG',
'Tables I and II replace the historical main tables for this revised method. They are computed exclusively from completed current tests; historical original-input values remain in the archived draft and are not pooled with these observations. The same-run input-A comparison in Table IV is the appropriate control for quantifying the representation improvement.':'Tables I and II use the enhanced representation and completed held-out tests. Historical original-input results are not pooled with these observations. The contemporaneous input-A comparison in Table IV supplies the control for quantifying the representation improvement.',
'The validation class analysis is retained separately in Figure 2.':'Figure 2 reports the validation class analysis separately from held-out testing.',
'The current full model\'s mean predicted sensor reliability':'The full model\'s mean predicted sensor reliability',
'The completed matrix now includes':'The evaluation includes',
'These results expand the evidence but do not establish state-of-the-art performance:':'The comparison does not establish state-of-the-art performance:',
'**Table I. Current P1 held-out test Macro-F1':'**Table I. P1 held-out test Macro-F1',
'**Table II. Current P2 held-out test Macro-F1':'**Table II. P2 held-out test Macro-F1',
'**Table III. New P2 validation results':'**Table III. P2 validation results',
'**Table VI. Current P1 model size':'**Table VI. P1 model size',
'*Figure 1. Completed P2 validation Macro-F1.':'*Figure 1. P2 validation Macro-F1.',
'The expanded comparison includes both external adaptations':'The comparison includes both external adaptations',
'This retained input-study diagnostic':'This input-study diagnostic',
}.items():
    s = s.replace(a,b)
old = 'All original 60 tasks and 20 additional external-model tasks completed, for 80 training/testing or existing-checkpoint evaluation tasks in total. The external stage comprises 20 new training runs and 240 scenario evaluations and finished on 28 November 2026. Held-out evaluation followed every new training run. The final three P2 HGT seeds were recovered after an interruption: the incomplete seed 2 was rerun from initialization with the unchanged configuration, and seeds 3 and 4 then ran normally. Completed runs were retained, and interrupted outputs were archived. Saved records include selected windows, configuration/source fingerprints, fitted scalers, best checkpoints, and test predictions. The updated tables aggregate each seed separately and use sample standard deviations; standard deviations across severities are not averaged.'
new = 'The evaluation comprises 80 training/testing or existing-checkpoint evaluation tasks: 60 tasks for the input study, native baselines, and QC ablations, plus 20 external-model training runs with 240 scenario evaluations. Held-out evaluation followed each new training run. For reproducibility, an interrupted P2 native-HGT seed 2 was rerun from initialization with the unchanged configuration; seeds 3 and 4 then ran normally. Completed runs were retained and interrupted outputs archived. Saved records include selected windows, configuration/source fingerprints, fitted scalers, best checkpoints, and test predictions. Each seed is aggregated separately before computing sample standard deviations; standard deviations across severities are not averaged.'
assert old in s
s=s.replace(old,new)
section('## IV. Conclusions','## References',r'''
## IV. Conclusions

QC-HGT combines a heterogeneous process graph with observable-input quality estimation and relation-conditioned consistency. The completed TEP experiments show that fixed training-set scaling and physical identities account for a large improvement over the original input. Under clean training, QC-HGT reaches clean Macro-F1 of 0.7542 ± 0.0276 and average robustness of 0.7161 ± 0.0254, below adapted LGF-MLTG on both endpoints (0.7567 ± 0.0113 and 0.7366 ± 0.0128). Under mixed-degradation training, QC-HGT achieves 0.7804 ± 0.0112, 0.7729 ± 0.0143, and 0.7748 ± 0.0108 on Clean, Seen Degradation, and Unseen Combination, exceeding adapted LGF-MLTG by 1.48–1.85 percentage points.

Same-backbone ablations isolate a smaller full-module improvement of approximately 1.3–1.4 points. Neither standalone module improves the no-module mean, so independent component benefits are not established. High false-alarm rates, severity-dependent rankings, and substantial training cost remain unresolved; adapted LGF-MLTG leads P1 average robustness and trains faster in this implementation. The findings are therefore conditional on the protocols, synthetic degradations, adaptation choices, and available budget. Broader author-verified comparisons, affected-sensor analyses, and practical safety-risk validation are necessary before drawing operational conclusions.
''')
(OUT/'manuscript.md').write_text(s)
for name in ['input_validation.png','class_validation.png','test_robustness.png','external_comparison.png']:
    shutil.copy2(SOURCE/name,OUT/'latex'/'figures'/name)
    shutil.copy2(SOURCE/name,OUT/name)
for name in ['verified_tables.json','verified_tables.csv','independent_audit.json','verification.json']:
    shutil.copy2(SOURCE/name,OUT/'evidence'/('source_'+name))
files = [p for p in SOURCE.rglob('*') if p.is_file()]
manifest={str(p.relative_to(SOURCE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
(OUT/'evidence'/'original_snapshot_sha256.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Prepared English manuscript; original snapshot preserved.')
