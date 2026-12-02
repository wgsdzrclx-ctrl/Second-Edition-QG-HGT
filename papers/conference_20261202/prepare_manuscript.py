"""Write the concise English conference paper and its evidence supplement.

Scientific source: the unchanged review of 29 November 2026.
Writing organization: docs/论文写作技巧.docx. No example-paper findings are used.
"""
from pathlib import Path
import hashlib
import json
import re
import shutil

OUT=Path(__file__).resolve().parent
OLD=OUT.parent/'conference_20261201'
REVIEW=OUT.parent/'revision_20261129'
s=(REVIEW/'manuscript.md').read_text()
tables=re.findall(r'^\|.*(?:\n\|.*)*',s,re.M)
assert len(tables)==8
refs=s[s.index('## References'):].strip()
author='Wu Zhou, Yuxiang Wang, Jisheng Qin*, Zijie Liu and Ruibing Zhao<br>\nSchool of Artificial Intelligence, Chuzhou University, Chuzhou, Anhui, China<br>\nCorresponding author: jisheng.qin@chzu.edu.cn'
diag='\n'.join(tables[5].splitlines()[:2]+[line for line in tables[5].splitlines()[2:] if '| Unseen Combination |' in line])
main=r'''# Graph Learning with Quality and Consistency Awareness for Safety Risk Identification

AUTHOR

## Abstract

Graph-based fault diagnosis uses process connections to combine measurements, but degraded observations can make the resulting messages unreliable. A low attention weight alone does not distinguish poor measurement quality from conflicting evidence between connected variables. We propose QC-HGT, a quality- and consistency-aware heterogeneous graph model that represents these two factors separately. One branch estimates sensor reliability from observable descriptors, while a second learns relation compatibility from edge pairs constructed without fault labels. Their outputs jointly adjust graph attention. Fixed training-set scaling and physical identities preserve the meaning of the input statistics. We evaluate the model on the 21-class Tennessee Eastman Process benchmark using five seeds under clean-training and mixed-degradation-training protocols. Under mixed training, QC-HGT reaches Macro-F1 of 0.7748 ± 0.0108 on unseen degradation combinations, exceeding adapted LGF-MLTG by 1.85 percentage points. Same-backbone ablations show a smaller joint-module gain of 1.34 points, distinct from the larger input-representation gain. Adapted LGF-MLTG leads average robustness under clean training. The results support joint quality and consistency modeling under mixed degradations, while identifying training cost and normal-condition false alarms as the main obstacles to practical monitoring.

**Index terms:** fault diagnosis; heterogeneous process graph; data quality; evidence consistency; robust classification.

## I. Introduction

Fault diagnosis in chemical processes depends on measurements from connected equipment. A disturbance can affect temperatures, pressures, flow rates, and control actions across several units, making isolated sensor readings difficult to interpret [1]. Process-topology graph models use these connections to combine evidence across variables [2], [3]. Their usefulness for safety-related monitoring also depends on how they handle measurements affected by noise, drift, missingness, and temporal misalignment.

Missing-feature learning [4] and statistical process monitoring [5] address aspects of imperfect process data. Graph convolution [6], graph attention [7], relational convolution [8], and heterogeneous graph transformers [9] provide ways to encode interactions and relation types. On the Tennessee Eastman Process (TEP) benchmark [10], recent approaches include GNN-TAM, which learns sensor adjacency matrices [11], and LGF-MLTG, which combines temporal encoding with local and global graph representations [12]. These approaches motivate a complementary question: how should a classifier distinguish the quality of a measurement from its compatibility with other evidence?

The distinction matters because an unusual observation may be a useful fault signal or a consequence of measurement degradation. An attention score alone does not reveal which factor affects a message. Input processing introduces a second difficulty: a change in scaling or variable identity can alter classification performance before any quality-aware mechanism is applied. A useful evaluation must therefore separate the effect of the representation from the contribution of the proposed modules.

We address these questions with QC-HGT. A heterogeneous process graph connects sensors, actuators, and process units. One branch estimates sensor reliability from observable descriptors; a second learns relation-conditioned compatibility from matching and mismatching node pairs. Both signals enter the attention logits before graph-level classification. We use fixed training-set scaling and physical identities, then compare input choices and modules separately. The study makes two contributions:

- We formulate quality- and consistency-aware message passing on a process graph, with separate supervision for observation reliability and relation compatibility and observable inputs at inference.
- We evaluate the method under two degradation protocols with five seeds, same-backbone module ablations, input controls, and external-model comparisons. The experiments distinguish representation gains from joint-module gains and quantify the tradeoff between classification quality and training cost.

## II. Proposed Method

### A. Process Graph and Input Representation

Each example is a 30-step window over 52 process variables, labeled by its endpoint as Normal or IDV1–IDV20. Runs are partitioned before windows are formed. The graph has 41 Sensor, 11 Actuator, and six Process Unit nodes, with 480 directed edges of six types: monitors, controls, flows_to, co_monitors, monitored_by, and controlled_by. The last two reverse the first two; co_monitors is bidirectional. The topology is fixed across the input experiments; Table S1 lists the endpoints.

For each variable $j$, a mean and scale are fitted to valid, uncorrupted training observations across all training classes. Overlapping windows count each run/time observation once. The fixed transformation is

$$
x'_{j,t}=\frac{x_{j,t}-\mu_{j,\mathrm{train}}}{\max(\sigma_{j,\mathrm{train}},10^{-6})}.
$$

Degradations are applied in physical units before scaling. Masks are retained, and validation and test data use the saved training scaler. Each Sensor or Actuator is described by seven statistics of valid observations: mean, population standard deviation, minimum, maximum, linear trend, final value, and final-minus-first difference. Invalid endpoints use zero fill. Process Unit statistics average the attached variables.

The enhanced representation concatenates these statistics with a 16-dimensional variable embedding and an eight-dimensional process-unit embedding; unit nodes use their unit embedding only. Type-specific projections produce 64-dimensional node states. IDs identify physical variables and units. The seven-statistic input LayerNorm used by the original representation is removed, while quality-descriptor normalization is retained. Section III-C evaluates these choices separately from the QC modules.

### B. Observable-Input Quality Estimation

The quality branch uses six descriptors computed in physical units: missing rate, adjacent-difference variance, high-frequency energy ratio, standardized historical deviation, repeated-value proportion, and timestamp delay. The last component is fixed at zero in these experiments. For Sensor descriptor $\mathbf a_j$, a LayerNorm–MLP estimator produces reliability $r_j$:

$$
r_j=\operatorname{sigmoid}\!\left(\operatorname{MLP}_q(\operatorname{LayerNorm}(\mathbf a_j))\right).
$$

Training targets combine normalized noise magnitude, actual missing fraction, drift magnitude, and shift magnitude, denoted by $\bar n_j$, $\bar m_j$, $\bar d_j$, and $\bar\delta_j$. Their normalization limits are 0.4, 0.4, 0.01, and eight; each penalty is clipped at one. Equal weights give

$$
\begin{aligned}
q_j^*&=\operatorname{clip}_{[0,1]}\!\left[1-\tfrac14(\bar n_j+\bar m_j+\bar d_j+\bar\delta_j)\right],\\
\mathcal L_q&=\frac{1}{41}\sum_{j\in S}(r_j-q_j^*)^2,
\end{aligned}
$$

where $S$ is the Sensor set. Actuator and Process Unit reliability is fixed at one. Degradation parameters provide training supervision only; inference uses the observable descriptors.

### C. Relation Consistency and Message Passing

For relation $\rho$, source $j$, and target $i$, learned projections produce $\mathbf h_j^\rho$ and $\mathbf h_i^\rho$. Together with relation embedding $\mathbf e_\rho$, they define compatibility as

$$
\begin{aligned}
\ell_{ij}^{\rho}&=\operatorname{MLP}_c\!\left([\mathbf h_j^\rho,\mathbf h_i^\rho,\mathbf e_\rho,|\mathbf h_j^\rho-\mathbf h_i^\rho|]\right),\\
c_{ij}^{\rho}&=\operatorname{sigmoid}(\ell_{ij}^{\rho}).
\end{aligned}
$$

Positive pairs are true edges within a window. Negative pairs use a non-neighbor target, the corresponding target in the next batch window, or a three-step boundary-padded shifted target. Unavailable negatives are omitted. Binary cross-entropy $\mathcal L_c$ weights positive and pooled-negative groups equally and is averaged over relations and layers. Pair construction uses no fault labels; compatibility describes relation matching, rather than causality.

Reliability and consistency adjust base attention logits $e_{ij}^{\rho}$, followed by normalization over incoming neighbors $\mathcal N_\rho(i)$:

$$
\begin{aligned}
\widetilde e_{ij}^{\rho}&=e_{ij}^{\rho}+\lambda_\rho\log(r_j+10^{-8})+\gamma_\rho c_{ij}^{\rho},\\
\alpha_{ij}^{\rho}&=\frac{\exp(\widetilde e_{ij}^{\rho})}{\sum_{k\in\mathcal N_\rho(i)}\exp(\widetilde e_{ik}^{\rho})}.
\end{aligned}
$$

Relation messages are combined with a type-specific self projection, then passed through ELU and dropout. The learned coefficients start at one and have unconstrained signs; lower reliability reduces attention when $\lambda_\rho>0$.

### D. Readout and Training Objective

Mean pooling within each node type yields three 64-dimensional vectors. Their concatenation feeds an MLP that predicts 21 class probabilities. Training minimizes unweighted classification cross-entropy with the auxiliary losses:

$$
\mathcal L=\mathcal L_{\mathrm{cls}}+0.5\mathcal L_q+0.2\mathcal L_c.
$$

Each module ablation disables its attention term and loss weight. The no-module QC backbone is the strict ablation control; native HGT is a separate architecture.

## III. Experiments and Discussion

### A. Setup and Comparison Protocol

TEP extended500 [10] contains 52 variables sampled every three minutes and 21 endpoint classes. We split source training runs 80/20 into training and validation, retaining the source test runs. Windows have length 30 and stride one. Each seed uses 5,000 training and 2,000 validation windows, with 2,000 test windows per scenario or P2 group. These caps define the evaluated budget.

All comparisons use seeds 0–4, AdamW with learning rate 0.001 and weight decay 0.0001, batch size 128, and at most 30 epochs. Validation Macro-F1 selects the checkpoint, with patience five and minimum improvement 0.0001. Current runs use deterministic CUDA execution on an RTX 3080 Ti. Model and input choices are fixed before held-out evaluation.

P1 trains and validates on clean data, then tests clean observations and individual degradations. P2 trains with mixed known degradations and validates on seen conditions. Drift + Time Shift, Noise + Continuous Missing, and Random Missing + Time Shift are reserved for unseen-combination testing. P2 reports Clean, Seen Degradation, and Unseen Combination.

GCN and native HGT use fixed-scale statistics and physical IDs. CNN retains temporal input with within-window normalization. GNN-TAM-adapted uses the pinned official architecture; LGF-MLTG-adapted is a paper-based implementation without author verification. Both external models receive the same training-only scaler and selected temporal windows as QC-HGT, but use different encoders. The shared optimizer and budget replace their original or unspecified training choices. These are complete-system comparisons; equal window and epoch caps do not imply equal computation. Supplementary Sections I–II provide the implementation details and data-matching checks.

We report means ± sample standard deviations across five seeds. Macro-F1 averages all 21 classes, assigning zero to undefined scores; each seed is scored separately. In P1, each degradation subtype averages four strengths. Missing combines random and continuous missingness; Avg. Robustness equally weights the five subtypes and excludes Clean. Accuracy, normal-condition false-alarm rate (FAR), expected calibration error (ECE), and negative log-likelihood (NLL) complement Macro-F1. Differences between seed means are descriptive, without a statistical-significance claim.

### B. Held-Out Performance and Module Ablation

TABLE_P1

QC-HGT reaches P1 clean Macro-F1 of 0.7542 and average robustness of 0.7161 (Table I), improving over native HGT by 1.76 and 1.65 percentage points. Adapted LGF-MLTG leads both endpoints at 0.7567 and 0.7366 and is stronger under noise. QC-HGT has the highest mean on Time Shift. Figure 1 shows how rankings change with severity: the aggregate advantage over a baseline does not hold at every noise or drift strength.

![Held-out noise and drift tests](test_robustness.png)

*Figure 1. P1 held-out Macro-F1 across noise and drift strengths. Error bars show five-seed sample standard deviations; all values are test results.*

TABLE_P2

Under P2 (Table II), QC-HGT has the highest reported mean in all three conditions. Its margins over adapted LGF-MLTG are 1.49, 1.48, and 1.85 percentage points on Clean, Seen Degradation, and Unseen Combination. The lower GNN-TAM-adapted means describe this shared-budget adaptation rather than its best attainable performance.

The same-backbone rows isolate a smaller contribution from the QC modules: the full model exceeds the no-module control by 1.39, 1.39, and 1.34 points. The corresponding paired-seed comparisons favor the full model in four, five, and four of five seeds. Either branch alone has a lower mean than the no-module control. These results favor the full configuration; they do not establish an independent benefit from either branch or demonstrate a synergistic interaction.

### C. Input Representation

The input study uses four cumulative variants: A, original statistics with input LayerNorm; B, fixed scaling without that LayerNorm; C, B plus physical identities; and D, C plus a shared temporal encoder. All retain both QC modules. Validation selected C before testing: its Macro-F1 is 0.7740 ± 0.0100, compared with 0.4426 ± 0.0219 for A, 0.7449 ± 0.0086 for B, and 0.7715 ± 0.0191 for D. Full validation and per-class results are provided in Table S2 and Figures S1–S2.

TABLE_INPUT

Table III confirms the representation gain on held-out data. C exceeds A by 32.61–33.04 percentage points across P2 conditions, whereas the joint-module increment in Table II is approximately 1.3–1.4 points. Most of the input gain appears in A→B, which changes scaling and LayerNorm together; those effects are not isolated. Adding identities in B→C further improves performance, while D does not exceed C on any mean test endpoint. C adds only 1.88% parameters relative to A. These controls distinguish representation quality from module contribution.

### D. Prediction Quality and Computational Cost

TABLE_DIAG

The P2 unseen-combination diagnostics in Table IV show higher Accuracy and lower ECE and NLL for QC-HGT than for both external adaptations. This supports better classification probabilities under the evaluated protocol. FAR, however, remains high: 76.73% of truly normal windows are classified as faults by the multiclass argmax rule. On Clean, QC-HGT's FAR is 75.28%, compared with 65.54% for native HGT, 70.55% for input A, and 80.17% for the no-module QC control. Thus classification gains do not translate into a consistent advantage in false alarms. Table S3 gives all P2 conditions; Table S4 reports P1 Accuracy separately from Macro-F1.

TABLE_COST

Table V reports measured P1 training and validation cost. QC-HGT has fewer parameters than the two external adaptations, but requires 2.225 hours per seed, compared with approximately 0.060 hours for either adaptation and 0.071 hours for native HGT. Its total-time ratio to native HGT is about 31.5. Parameter count alone therefore does not explain practical cost. These measurements include validation and reflect actual early stopping; inference latency, FLOPs, and peak memory were not benchmarked.

The evaluation is limited to one simulated process, synthetic degradations, and a fixed window budget. External architectures did not receive comparable hyperparameter searches, and the LGF-MLTG implementation includes declared choices. Mean sensor reliability remains near 0.993 across P2 conditions; affected-versus-unaffected sensor discrimination has not been established. Together with the high FAR and training cost, these findings identify the next validation priorities: selective quality estimation, efficient inference, and reliable alarm decisions.

## IV. Conclusions

QC-HGT separates observation quality from relation compatibility and combines both signals in heterogeneous process-graph attention. Five-seed TEP experiments show that the complete configuration improves P2 Macro-F1 over the evaluated baselines, including a 1.85-point margin over adapted LGF-MLTG on unseen degradation combinations. Controlled comparisons attribute the larger gains to the input representation and a smaller 1.34–1.39-point increment to the joint modules. Adapted LGF-MLTG remains stronger in P1 average robustness. These gains come with substantial training cost and persistent false alarms. Future work should test sensor-level reliability and reduce these costs before extending the method to practical monitoring.

REFERENCES
'''
replacements={
'AUTHOR':author,
'TABLE_P1':'**Table I. P1 test Macro-F1, mean ± sample SD. Bold marks the highest displayed mean.**\n\n'+tables[1],
'TABLE_P2':'**Table II. P2 test Macro-F1, mean ± sample SD. Only the QC-backbone rows are module ablations. Bold marks the highest displayed mean.**\n\n'+tables[2],
'TABLE_INPUT':'**Table III. P2 input-study test Macro-F1, mean ± sample SD. All variants retain both QC modules.**\n\n'+tables[4],
'TABLE_DIAG':'**Table IV. P2 unseen-combination diagnostics, mean ± sample SD. Higher Accuracy and lower FAR, ECE, and NLL are better.**\n\n'+diag,
'TABLE_COST':'**Table V. P1 model size and measured training cost, including validation.**\n\n'+tables[6],
'REFERENCES':refs,
}
for key,value in replacements.items():main=main.replace(key,value)
(OUT/'manuscript.md').write_text(main)

supp=r'''# Supplementary Material: Graph Learning with Quality and Consistency Awareness for Safety Risk Identification

AUTHOR

## I. Graph and Implementation Details

This supplement contains implementation and diagnostic details supporting the main paper. All experimental values are taken from the 29 November 2026 review. Moving them out of the main text changes their presentation, not their evaluation status. Reference numbers follow the main paper.

**Table S1. Fixed process-graph relations. The graph contains 58 nodes and 480 directed edges.**

TABLE_RELATION

The graph mapping is fixed across all input variants. Sensor and Actuator nodes use seven statistics; the associated physical-variable and unit embeddings have dimensions 16 and eight. Process Unit statistics average attached variables. GCN and native HGT use a zero-filled variable-ID slot for unit nodes. The saved scaler is fitted to unique valid, uncorrupted observations covered by selected training windows, including all training classes. B/C/D share this scaler within each seed. IDs encode physical identities, not fault labels, run identifiers, or sample indices.

Variant D adds two causal convolution layers with kernel size three, dilations one and two, and a 32-dimensional output. The shared temporal encoder receives standardized observations, observation masks, and valid adjacent differences. Input A retains the original seven-statistic LayerNorm. B removes it while introducing fixed scaling; C adds identities. Quality-descriptor LayerNorm is retained throughout, and the quality branch operates on physical-unit inputs.

GNN-TAM-adapted uses the official code at commit ddbe6af03b69677a8bf7084895dbdadeaa22cb57 (MIT license). It retains directed learned adjacency, one GNN module, hidden width 1024, alpha 0.1, node BatchNorm, min-pooling skip readout, no top-k restriction, and zero additional nodes. The output head and window length follow this benchmark. Shared AdamW and early stopping replace the original optimizer schedule and class weighting.

LGF-MLTG-adapted combines a shared unidirectional LSTM, thresholded Pearson graph, two GraphSAGE layers, soft graph pooling, one post-pooling GraphSAGE layer, and a local/global classifier. The correlation threshold is 0.5, with eight clusters. Fixed choices where the paper is incomplete are LSTM/graph width 64, local MLP width 32, classifier width 128, no dropout, one 52-to-8 pooling stage, and auxiliary pooling weight 0.1. The pooling loss is per-graph Frobenius link error divided by the squared node count plus mean assignment entropy. GraphSAGE averages non-self neighbors using adjacency support; signed Pearson weights remain in coarsening and link reconstruction. Correlations are computed after missing-value filling. This is a paper-based adaptation without author verification.

Both external models receive 52-variable, 30-step windows with the exact QC-HGT training scaler; missing values are filled with standardized zero. They use neither QC quality targets nor the fixed process-unit graph. Their windows, clean-observation fingerprints, scaler parameters, and per-scenario test selections match the corresponding QC-HGT runs. Settings were frozen before testing, without an external-model hyperparameter search. Comparisons consequently concern the specified complete-system configurations.

## II. Evaluation and Reproducibility

Available training, validation, and test run counts are 8,400, 2,100, and 10,500. Window caps are 5,000/2,000/2,000; the test cap applies independently to each P1 scenario or P2 group. Within each seed, input variants share selected windows, raw observations, source files, and training rules; B/C/D also share fitted scales. Models are initialized and trained independently. Different widths and early stopping mean that equal caps do not enforce equal FLOPs.

P1 averages four strengths within each of noise, random missingness, continuous missingness, drift, and time shift. Missing combines the eight missingness conditions. Average Robustness gives equal weight to the five subtype averages, excludes Clean, and is not the unweighted average of the four displayed degradation columns. Five-seed means and sample standard deviations are calculated after within-seed aggregation. P2 scores each 2,000-window group before seed aggregation. Undefined per-class F1 is zero, and predictions are not pooled across seeds.

The selected clean test set contains 343 Normal windows and 76–87 windows per fault class. Accuracy and Macro-F1 therefore quantify different aspects of performance. FAR is the fraction of truly normal windows assigned any fault by multiclass argmax, rather than an independently calibrated alarm threshold. Validation scores support checkpoint and input selection and are not held-out performance estimates. Future uncertainty analyses should account for dependence between overlapping windows.

The evaluation contains 80 training/testing or existing-checkpoint evaluation tasks: 20 existing A/B/C/D checkpoints tested under P2, 15 new P2 module runs, 20 native-model P1 runs, five P2 native-HGT runs, and 20 external-model runs. The existing five C checkpoints supply the full-model P2 row. The external runs include 240 test-scenario evaluations. An interrupted P2 native-HGT seed 2 was rerun from initialization using the unchanged configuration; seeds 3 and 4 subsequently completed. Saved evidence includes selected windows, configuration/source fingerprints, scalers, best checkpoints, and predictions. The retained audit verified all 80 test records and independently recomputed the external prediction metrics and exported aggregates.

## III. Input-Selection Diagnostics

**Table S2. P2 validation results, mean ± sample SD. Time includes training and validation.**

TABLE_VALIDATION

B improves on A by 30.23 percentage points in validation Macro-F1; C improves on B by 2.92 points, with positive differences in all five paired seeds. The A→B comparison changes scaling and input LayerNorm jointly. C improves on A by 33.15 points, while seed SD decreases from 2.19 to 1.00 points. Its parameter increase is 1.88%. Mean time per epoch is approximately 327.8 s for A and 328.5 s for C.

D improves over C for three seeds and decreases for two, giving a mean difference of −0.25 points. Its mean time per epoch is 464.5 s, about 41.4% higher than C. Actual epoch counts are A: 30/30/30/30/30; B: 30/23/24/30/24; C: 30/30/25/30/30; and D: 30/16/30/30/30. These validation results motivated selecting C before testing. No test-based reselection was performed.

![Five-seed validation comparison](input_validation.png)

*Figure S1. P2 validation Macro-F1 for the four input variants. Dots show seeds; bars and error bars show means and sample SD. These are validation diagnostics.*

C improves mean validation F1 for all 21 classes relative to A. Large changes include IDV7 (2.68% to 100.00%), IDV4 (8.84% to 97.84%), and IDV5 (24.43% to 98.55%). Normal, IDV3, IDV9, and IDV15 remain difficult. These numbers are not substituted for held-out class scores.

![Class-level validation comparison](class_validation.png)

*Figure S2. Mean per-class validation F1 across five seeds for A and C.*

## IV. Full Diagnostic and Accuracy Results

**Table S3. All P2 test diagnostics, mean ± sample SD. Higher Accuracy and lower FAR, ECE, and NLL are better.**

TABLE_FULL_DIAG

QC-HGT's clean Accuracy is 71.44%, whereas its clean Macro-F1 is 78.04%. On unseen combinations, its Accuracy is 70.97% and FAR is 76.73%, compared with 69.25% and 79.77% for adapted LGF-MLTG. High false-alarm rates remain a practical limitation despite better class discrimination and lower calibration metrics.

Mean predicted sensor reliability is 0.9936, 0.9931, and 0.9930 on P2 Clean, Seen Degradation, and Unseen Combination. These averages include unaffected sensors and do not establish selective damage identification. An affected-versus-unaffected analysis remains outstanding. The learned consistency score is a compatibility signal, not a causal effect or a sensor-health measurement.

**Table S4. P1 held-out Accuracy, mean ± sample SD. Aggregation follows main-paper Table I; bold marks the highest displayed mean.**

TABLE_ACCURACY

Under P1 clean testing, QC-HGT has Accuracy 0.6921 and adapted LGF-MLTG 0.6909, while their Macro-F1 ranking is reversed (0.7542 versus 0.7567). Adapted LGF-MLTG has higher Noise, Drift, and Avg. Robustness Accuracy, whereas QC-HGT has higher Clean, Missing, and Time Shift means. At noise strength 0.4, CNN Macro-F1 is 0.5716 versus QC-HGT 0.5084; at drift strength 0.01, native HGT scores 0.6420 versus QC-HGT 0.6309. These reversals qualify aggregate robustness comparisons.

![External model test comparison](external_comparison.png)

*Figure S3. QC-HGT and external adaptations on principal P1/P2 Macro-F1 endpoints. Error bars show five-seed sample SD. This figure summarizes the main-paper tables rather than an additional experiment.*
'''
for key,value in {'AUTHOR':author,'TABLE_RELATION':tables[0],'TABLE_VALIDATION':tables[3],'TABLE_FULL_DIAG':tables[5],'TABLE_ACCURACY':tables[7]}.items():supp=supp.replace(key,value)
(OUT/'supplementary.md').write_text(supp)
for name in ['input_validation.png','class_validation.png','test_robustness.png','external_comparison.png']:
 for dest in [OUT/name,OUT/'latex/figures'/name]:shutil.copy2(REVIEW/name,dest)
for name in ['verified_tables.json','verified_tables.csv','independent_audit.json','verification.json']:
 shutil.copy2(REVIEW/name,OUT/'evidence'/('source_'+name))
manifest={str(p.relative_to(REVIEW)):hashlib.sha256(p.read_bytes()).hexdigest() for p in REVIEW.rglob('*') if p.is_file()}
(OUT/'evidence/original_snapshot_sha256.json').write_text(json.dumps(manifest,indent=2)+'\n')
prior={str(p.relative_to(OLD)):hashlib.sha256(p.read_bytes()).hexdigest() for p in OLD.rglob('*') if p.is_file()}
(OUT/'evidence/prior_conference_sha256.json').write_text(json.dumps(prior,indent=2)+'\n')
print('Prepared concise main manuscript and full supporting supplement.')
print('Abstract words:',len(main.split('## Abstract\n\n')[1].split('\n\n**Index')[0].split()))
