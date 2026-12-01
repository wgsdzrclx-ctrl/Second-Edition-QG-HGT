# Graph Learning with Quality and Consistency Awareness for Safety Risk Identification

Wu Zhou, Yuxiang Wang, Jisheng Qin*, Zijie Liu and Ruibing Zhao<br>
School of Artificial Intelligence, Chuzhou University, Chuzhou, Anhui, China<br>
Corresponding author: jisheng.qin@chzu.edu.cn

## Abstract

Degraded process measurements can propagate unreliable or conflicting information through graph-based fault classifiers. We investigate quality- and consistency-aware heterogeneous graph learning (QC-HGT) on the 21-class Tennessee Eastman Process extended500 benchmark. The model combines a process graph, training-set standardization, fixed physical identities, and separately supervised reliability and relation-consistency branches. Their outputs adjust attention using observable inputs at inference. Five-seed evaluations distinguish input-representation gains from module contributions under clean training (P1) and mixed-degradation training (P2). In P1, QC-HGT achieves clean Macro-F1 of 0.7542 ± 0.0276 and average robustness of 0.7161 ± 0.0254; adapted LGF-MLTG achieves higher means of 0.7567 ± 0.0113 and 0.7366 ± 0.0128. In P2, QC-HGT achieves 0.7804 ± 0.0112, 0.7729 ± 0.0143, and 0.7748 ± 0.0108 on clean observations, seen degradations, and unseen combinations, respectively. The unseen-combination mean exceeds adapted LGF-MLTG by 1.85 percentage points. Same-backbone ablations attribute only 1.34–1.39 points to the full pair of modules; neither module alone improves the no-module mean. The much larger improvement over the original input therefore principally concerns representation. External methods are evaluated under adapted protocols, and LGF-MLTG is a paper-based implementation without author verification. High normal-condition false-alarm rates, substantial training cost, and protocol-dependent rankings limit the findings to classification under the evaluated budget and synthetic degradations; they do not establish statistical significance or deployment readiness.

**Index terms:** fault diagnosis; heterogeneous process graph; data quality; evidence consistency; input representation; Tennessee Eastman Process.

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

## II. Proposed Method

### A. Problem Formulation and Process Graph

A run contains 52 process variables. A sample is a window of W = 30 observations, with endpoint label Normal or IDV1–IDV20. Windows are constructed after independent runs have been assigned to training, validation, or testing. For a window ending at time $t$, the graph $G_t$ contains nodes $V$, directed edges $E$, window observations $X_t$, and relation types $R$. With trainable parameters $\theta$, classification is expressed as

$$
G_t=(V,E,X_t,R), \qquad \mathbf{p}_t=f_\theta(G_t)\in\mathbb{R}^{21}.
$$

The graph contains 41 Sensor nodes, 11 Actuator nodes, six Process Unit nodes, and 480 directed edges. Its fixed process mapping is unchanged in the input experiments.

| Relation | Directed endpoints | Reverse handling |
| --- | --- | --- |
| monitors | Sensor → Process Unit | monitored_by |
| controls | Actuator → Process Unit | controlled_by |
| flows_to | Process Unit → Process Unit | None |
| co_monitors | Sensor → Sensor | Both directions |
| monitored_by | Process Unit → Sensor | Reverse of monitors |
| controlled_by | Process Unit → Actuator | Reverse of controls |

### B. Input Representation and Physical Identities

Each Sensor or Actuator has seven window statistics: mean, population standard deviation, minimum, maximum, linear trend, last value, and last-minus-first difference. Invalid observations are excluded; invalid endpoints use the configured zero fill. Process Unit statistics are averages over attached variables. The original representation applies LayerNorm to the seven statistics before type-specific projection to 64 dimensions. It has no physical-variable or unit-ID embeddings.

The enhanced representation fits a separate mean and scale for each variable using only valid, uncorrupted observations covered by the selected training windows. Overlapping windows do not count a run/time observation more than once. All training classes are included in this fit. The transformation is:

$$
x'_{j,t}=\frac{x_{j,t}-\mu_{j,\mathrm{train}}}{\max(\sigma_{j,\mathrm{train}},10^{-6})}.
$$

Degradations are applied in physical units before this fixed transformation. Observation masks are retained, and statistics are computed from transformed valid observations. Validation and test data do not refit the scaler. The scaler and its fingerprint are saved with the checkpoint. Only the seven-statistic input LayerNorm is removed; the quality-descriptor normalization is retained. The quality branch continues to use observable descriptors from physical-unit inputs.

Physical-variable identities are encoded by 16-dimensional learned embeddings shared across the 52 variables; process-unit identities use eight dimensions. Sensor and Actuator statistics are concatenated with their variable and associated-unit embeddings; Process Unit statistics use their unit embedding. The resulting vectors are projected to 64 dimensions. IDs represent fixed physical identities, never fault labels, run identifiers, or sample indices.

Four cumulative variants are compared: A, the original input; B, fixed scaling and removal of input LayerNorm; C, B plus identities; and D, C plus a shared temporal encoder. D encodes standardized observations, masks, and valid adjacent differences with two causal convolution layers, kernel size three, dilations one and two, and a 32-dimensional output. C was selected using validation Macro-F1 before the new test evaluations. The main test tables use this enhanced representation; A/B/D remain input-study controls.

### C. Observable-Input Quality Estimation

Noise, drift, random or continuous missingness, and boundary-padded time shifts are applied to selected process variables. A training quality target is the clipped value one minus equally weighted penalties for normalized noise magnitude, actual missing fraction, drift magnitude, and shift magnitude. The four weights are 0.25; normalization limits are 0.4, 0.4, 0.01, and eight, respectively. Writing the clipped normalized penalties as $\bar n_j$, $\bar m_j$, $\bar d_j$, and $\bar\delta_j$, the target is

$$
q_j^*=\operatorname{clip}_{[0,1]}\!\left[1-\tfrac14(\bar n_j+\bar m_j+\bar d_j+\bar\delta_j)\right].
$$

Six observable descriptors are used: missing rate, adjacent-difference variance, high-frequency energy ratio, standardized historical deviation, repeated-value proportion, and a timestamp-delay component fixed at zero in these experiments. A LayerNorm–MLP–sigmoid estimator produces Sensor reliability r. Its auxiliary loss Lq is mean squared error against the training quality target over the 41 sensors. Actuator and Process Unit reliability is fixed to one. For descriptor vector $\mathbf{a}_j$ and Sensor set $S$, the estimator and loss are

$$
\begin{aligned}
r_j&=\operatorname{sigmoid}\!\left(\operatorname{MLP}_q(\operatorname{LayerNorm}(\mathbf{a}_j))\right),\\
\mathcal{L}_q&=\frac{1}{|S|}\sum_{j\in S}(r_j-q_j^*)^2,\qquad |S|=41.
\end{aligned}
$$

Predicted reliability is not a sensor-health measurement, and injected degradation parameters are not inference inputs.

### D. Relation-Conditioned Consistency and Attention

For each directed relation, learned source and target projections and a relation embedding form the input to a consistency MLP. For source $j$, target $i$, and relation $\rho$, projected embeddings $\mathbf{h}_j^\rho$ and $\mathbf{h}_i^\rho$ and relation embedding $\mathbf{e}_\rho$ define

$$
\begin{aligned}
\ell_{ij}^{\rho}&=\operatorname{MLP}_c\!\left([\mathbf{h}_j^\rho,\mathbf{h}_i^\rho,\mathbf{e}_\rho,|\mathbf{h}_j^\rho-\mathbf{h}_i^\rho|]\right),\\
c_{ij}^{\rho}&=\operatorname{sigmoid}(\ell_{ij}^{\rho}).
\end{aligned}
$$

Here $c_{ij}^{\rho}$ is the learned compatibility. Positive pairs are true edges within one window. Negative pairs use a non-neighbor target, a target from the next batch window, or a three-step boundary-padded shifted target; unavailable negatives are omitted. Positive and pooled-negative groups receive equal weight in the binary cross-entropy loss Lc, averaged across relations and layers. Sampling does not access fault labels. This compatibility is neither a causal effect nor merely feature similarity.

Relation-aware attention adds quality and consistency adjustments to the base logit:

$$
\widetilde e_{ij}^{\rho}=e_{ij}^{\rho}+\lambda_\rho\log(r_j+10^{-8})+\gamma_\rho c_{ij}^{\rho}.
$$

For the incoming neighbors $\mathcal{N}_\rho(i)$ of target $i$ under relation $\rho$, attention is normalized as

$$
\alpha_{ij}^{\rho}=\frac{\exp(\widetilde e_{ij}^{\rho})}{\sum_{k\in\mathcal{N}_\rho(i)}\exp(\widetilde e_{ik}^{\rho})}.
$$ Relation messages and a type-specific self projection are combined, followed by ELU and dropout. The coefficients λ and γ are initialized at one but have unconstrained signs. Consequently, suppression of unreliable messages is conditional on a positive learned λ; it is not guaranteed by the parameterization.

### E. Graph Readout and Joint Learning

Type-wise mean pooling concatenates Sensor, Process Unit, and Actuator embeddings into a 192-dimensional graph representation. An MLP produces 21 class probabilities. The complete model optimizes ordinary unweighted classification cross-entropy plus auxiliary losses:

$$
\mathcal{L}=\mathcal{L}_{\mathrm{cls}}+0.5\mathcal{L}_q+0.2\mathcal{L}_c.
$$

A module ablation disables both the corresponding attention term and its auxiliary loss. Native HGT has a different backbone and is an external comparator. A separate QC-backbone configuration with both modules disabled supplies the strict no-module control.

## III. Experiments and Discussion

### A. Dataset, Evaluation Protocols, and Reproducibility

TEP extended500 [10] has 52 variables and 21 classes sampled at three-minute intervals. Source training runs are divided 80/20 before windowing; source test runs are retained. Available run counts are 8,400/2,100/10,500 for training/validation/testing. Experiments use stride one and a fixed budget of 5,000/2,000/2,000 sampled windows. Candidate selection uses only training and validation observations, followed by separate held-out testing. The 2,000-window test cap applies to each evaluated scenario or P2 group. These are budget-limited experiments, not training on all available windows.

All runs use seeds 0–4, AdamW, learning rate 0.001, weight decay 0.0001, batch size 128, and at most 30 epochs. Early stopping monitors validation Macro-F1 with patience five and minimum improvement 0.0001; the best validation checkpoint is retained. All current runs use deterministic CUDA execution on an RTX 3080 Ti. Historical runtime measurements from other hardware are excluded from the current cost comparison.

P1 trains and validates on clean observations, then tests clean and individual degradation conditions. P2 trains with mixed known degradations and validates only on seen conditions. Drift + Time Shift, Noise + Continuous Missing, and Random Missing + Time Shift are reserved for unknown-combination testing. P2 test endpoints are Clean, Seen Degradation, and Unseen Combination; these correspond to the saved clean, known-group, and unseen-combination evaluations.

Macro-F1 averages all 21 class F1 scores, assigning zero to undefined scores. Unless explicitly stated otherwise, values are on the 0–1 scale and report mean ± sample standard deviation (ddof = 1) over five seeds. Each seed is scored separately; predictions are not pooled across seeds. Validation values are used for checkpoint and candidate selection and must not be interpreted as unbiased test estimates. Improvements are descriptive; no significance claim is made from seed means alone.

For the new A/B/C/D runs, saved manifests confirm identical selected windows, raw selected observations, source files, and training rules within each seed. B/C/D also share the fitted scaler. All variants are initialized and trained independently. Different parameter counts and early stopping can change actual computation despite shared budget limits. The completed evaluation comprises 20 existing A/B/C/D checkpoints tested under P2, 15 new P2 QC-module training runs, 20 P1 training runs, and five P2 native-HGT training runs. The existing five C checkpoints supply the full-model P2 row. Test-window selections agree across compared models within each protocol and seed; C-based graph comparisons also share training/validation windows and fitted scales. The selected clean test sample has 343 Normal windows out of 2,000, with 76–87 per fault class. Accuracy and Macro-F1 therefore need not coincide.

### B. Baselines, Adaptations, and Controlled Comparisons

Two external graph methods extend the comparison: GNN-TAM [11], using the authors' published code, and LGF-MLTG [12], using an independent implementation of the paper. Both receive the 52-variable, 30-step temporal window with the exact training-only scaler used by QC-HGT, and missing observations are filled with standardized zero. They do not use QC quality targets, process-unit nodes, or the fixed process edges. Their train/validation windows, clean observation fingerprints, scaler parameters, and per-scenario test-window selections match the corresponding QC-HGT run. These are comparisons of complete systems with different encoders, not architecture-only ablations.

The GNN-TAM code is pinned to AIRI-Institute/gnn-tam commit ddbe6af03b69677a8bf7084895dbdadeaa22cb57 (MIT license). We retain its directed learned adjacency, one GNN module, hidden width 1024, alpha 0.1, node BatchNorm, min-pooling skip readout, no top-k restriction, and zero additional nodes. Its output head and window size follow this benchmark; the shared AdamW/early-stopping protocol replaces the original training script's optimizer schedule and class weighting. Consequently, these results are not a reproduction of its published benchmark numbers.

LGF-MLTG combines a shared unidirectional LSTM, thresholded Pearson graph, two GraphSAGE layers, soft graph pooling, one post-pooling GraphSAGE layer, and a local/global fused classifier [12]. We use the paper's correlation threshold 0.5 and eight clusters. The following incompletely specified details are fixed implementation choices: LSTM/graph width 64, local MLP width 32, classifier width 128, no dropout, one 52-to-8 pooling stage, and auxiliary pooling weight 0.1. The pooling loss adds per-graph Frobenius link error divided by the squared node count to mean assignment entropy. GraphSAGE averages non-self neighbors using adjacency support; signed Pearson weights are retained in coarsening and link reconstruction. Correlations are computed after missing-value filling. We found no official implementation during preparation; all tables therefore label this method LGF-MLTG-adapted, a paper-based implementation not verified by its authors.

Both external models use the same five seeds, window caps, learning rate, optimizer, batch size, and early-stopping rule as the current experiments. Settings were frozen before their held-out evaluation; no external-model hyperparameter search was conducted. Their benchmark adaptation and unequal computation limit interpretation of both favorable and unfavorable comparisons.

Table I reports the P1 held-out comparisons. GCN and native HGT receive the same seven fixed-scale statistics, 16-dimensional variable IDs, and eight-dimensional unit IDs; unit nodes use a zero-filled variable-ID slot. Their architectures remain distinct from QC-HGT. CNN retains its temporal input and within-window normalization. Consequently, the table compares complete configurations rather than isolating architecture under identical encoders.

Within each seed, Noise, Drift, and Time Shift average four intensities, and Missing averages eight random/continuous conditions. Average Robustness is the equal-weight average of five degradation subtypes (noise, random missingness, continuous missingness, drift, and shift), each averaged over four strengths. It excludes Clean and is not the unweighted average of the four displayed degradation columns. Only after this aggregation are five-seed means and sample standard deviations calculated.

**Table I. P1 held-out test Macro-F1, mean ± sample SD over five seeds. Bold denotes the highest displayed mean.**

| Model | Clean | Noise | Missing | Drift | Time Shift | Avg. Robustness |
| --- | --- | --- | --- | --- | --- | --- |
| CNN | 0.5816 ± 0.0102 | 0.5770 ± 0.0091 | 0.5754 ± 0.0110 | 0.5728 ± 0.0134 | 0.5513 ± 0.0130 | 0.5704 ± 0.0112 |
| GCN + fixed scale/ID | 0.6369 ± 0.0171 | 0.5456 ± 0.0119 | 0.6368 ± 0.0173 | 0.5986 ± 0.0162 | 0.6379 ± 0.0160 | 0.6111 ± 0.0155 |
| Native HGT + fixed scale/ID | 0.7366 ± 0.0303 | 0.5911 ± 0.0247 | 0.7372 ± 0.0302 | 0.6955 ± 0.0373 | 0.7367 ± 0.0299 | 0.6996 ± 0.0301 |
| GNN-TAM-adapted [11] | 0.4593 ± 0.0633 | 0.3461 ± 0.0560 | 0.4451 ± 0.0662 | 0.4251 ± 0.0561 | 0.4576 ± 0.0648 | 0.4238 ± 0.0613 |
| LGF-MLTG-adapted [12] | **0.7567 ± 0.0113** | **0.7130 ± 0.0142** | **0.7550 ± 0.0132** | **0.7059 ± 0.0124** | 0.7541 ± 0.0118 | **0.7366 ± 0.0128** |
| Full QC-HGT (C input) | 0.7542 ± 0.0276 | 0.6182 ± 0.0181 | 0.7540 ± 0.0270 | 0.6990 ± 0.0331 | **0.7552 ± 0.0275** | 0.7161 ± 0.0254 |

Among the evaluated configurations, adapted LGF-MLTG has the highest Macro-F1 mean in Clean, Noise, Missing, Drift, and Avg. Robustness; QC-HGT retains the highest Time Shift mean. LGF-MLTG exceeds QC-HGT by 0.25 percentage points on Clean, 9.48 points on Noise, and 2.06 points on Avg. Robustness. The clean difference is small relative to the seed variation; no statistical significance is asserted. QC-HGT's clean score exceeds identity-enhanced HGT by 1.76 percentage points and CNN by 17.26 points; its average robustness exceeds HGT by 1.65 points. These aggregate rankings do not hold at every intensity: at noise strength 0.4, CNN scores 0.5716 versus QC-HGT 0.5084, and at drift strength 0.01 native HGT scores 0.6420 versus QC-HGT 0.6309. Figure 3 makes these limits visible. Missingness and shifts leave the aggregate-statistic graph classifiers comparatively stable under the tested perturbations; this is not evidence of robustness to arbitrary outages or misalignment.

**Table II. P2 held-out test Macro-F1, mean ± sample SD over five seeds. HGT and QC variants use fixed-scale statistics and identities; the external models use fixed-scale temporal windows. Only the QC-backbone rows are strict module ablations. Bold denotes the highest displayed mean.**

| Model | Clean | Seen Degradation | Unseen Combination |
| --- | --- | --- | --- |
| Native HGT + fixed scale/ID | 0.7495 ± 0.0293 | 0.7407 ± 0.0282 | 0.7416 ± 0.0304 |
| GNN-TAM-adapted [11] | 0.5137 ± 0.0520 | 0.5062 ± 0.0497 | 0.5022 ± 0.0482 |
| LGF-MLTG-adapted [12] | 0.7655 ± 0.0135 | 0.7581 ± 0.0181 | 0.7563 ± 0.0177 |
| QC backbone, no modules | 0.7665 ± 0.0221 | 0.7590 ± 0.0230 | 0.7614 ± 0.0231 |
| QC backbone + Quality only | 0.7626 ± 0.0228 | 0.7560 ± 0.0220 | 0.7542 ± 0.0223 |
| QC backbone + Consistency only | 0.7578 ± 0.0368 | 0.7486 ± 0.0410 | 0.7513 ± 0.0431 |
| Full QC-HGT (C input) | **0.7804 ± 0.0112** | **0.7729 ± 0.0143** | **0.7748 ± 0.0108** |

QC-HGT exceeds adapted LGF-MLTG by 1.49, 1.48, and 1.85 percentage points on P2 Clean, Seen Degradation, and Unseen Combination. These are descriptive five-seed mean differences under the adapted protocol. GNN-TAM-adapted has lower means in both protocols; the fixed budget, initialization sensitivity, and changes from its original training setup prevent an inference about the published method under its own benchmark. The full model improves over native HGT by 3.10, 3.22, and 3.32 percentage points on Clean, Seen Degradation, and Unseen Combination, respectively. The stricter comparison against the same QC backbone with both modules disabled yields gains of 1.39, 1.39, and 1.34 points. Full-model scores exceed that control for four, five, and four of the five paired seeds, respectively. Quality-only and Consistency-only both have lower means than the no-module control across all three endpoints. Thus the observed full-configuration benefit does not establish that each component independently improves classification, nor prove a synergistic interaction or statistical significance.

Tables I and II use the enhanced representation and completed held-out tests. Historical original-input results are not pooled with these observations. The contemporaneous input-A comparison in Table IV supplies the control for quantifying the representation improvement.

### C. Validation-Based Input Selection

Table III reports completed P2 validation results from 20 independent runs. All groups retain the complete quality and consistency mechanisms. The table isolates cumulative input choices, not those modules' independent contributions.

**Table III. P2 validation results; mean ± sample SD. Time includes training and validation.**

| Group | Representation | Accuracy | Macro-F1 | Parameters | Mean time (h) |
| --- | --- | --- | --- | ---: | ---: |
| A | Original statistics + input LayerNorm | .4641 ± .0201 | .4426 ± .0219 | 235,110 | 2.73 |
| B | Fixed scaling, no input LayerNorm | .7427 ± .0093 | .7449 ± .0086 | 235,068 | 2.40 |
| C | B + physical identities | **.7700 ± .0095** | **.7740 ± .0100** | 239,532 | 2.65 |
| D | C + shared TCN | .7696 ± .0185 | .7715 ± .0191 | 249,100 | 3.51 |

B improves on A by 30.23 percentage points in Macro-F1, and C improves on B by 2.92 points; both comparisons are positive for all five paired seeds. The A-to-B contrast changes scaling and input LayerNorm jointly and cannot identify either operation's isolated effect. C improves on A by 33.15 points, while its seed SD decreases from 2.19 to 1.00 points. Its parameter count increases by 1.88%, and mean time per epoch is approximately 328.5 s versus 327.8 s for A.

D improves over C for three seeds and decreases for two, yielding a mean difference of −0.25 points. Its mean time per epoch is 464.5 s, about 41.4% higher than C. Actual epoch counts are A: 30/30/30/30/30; B: 30/23/24/30/24; C: 30/30/25/30/30; and D: 30/16/30/30/30. Total runtime differences partly reflect early stopping, not inference efficiency. These validation findings motivated selecting C before held-out testing under the present budget; they do not exclude benefits from TCN under a different training budget.

![Five-seed validation comparison](input_validation.png)

*Figure 1. P2 validation Macro-F1. Dots are individual seeds; bars show means and error bars show sample SD. These values are not held-out test performance.*

### D. Held-Out Input Gains and Diagnostic Analysis

Table IV evaluates all A/B/C/D checkpoints on the same P2 test endpoints after candidate C was fixed from validation. These are distinct from the validation values in Table III. C exceeds the original-input A control by 32.61, 32.49, and 33.04 percentage points on Clean, Seen Degradation, and Unseen Combination. The A-to-B increase remains much larger than the B-to-C increase, supporting the importance of fixed scaling and removal of input LayerNorm together; their separate contributions are not isolated. D does not exceed C in any of the three mean test scores. No test-based candidate reselection was performed.

**Table IV. P2 input-study held-out test Macro-F1, mean ± sample SD over five seeds. All variants retain both QC modules.**

| Input variant | Clean | Seen Degradation | Unseen Combination |
| --- | --- | --- | --- |
| A | 0.4544 ± 0.0235 | 0.4480 ± 0.0192 | 0.4444 ± 0.0208 |
| B | 0.7474 ± 0.0054 | 0.7440 ± 0.0050 | 0.7437 ± 0.0050 |
| C | 0.7804 ± 0.0112 | 0.7729 ± 0.0143 | 0.7748 ± 0.0108 |
| D | 0.7753 ± 0.0108 | 0.7714 ± 0.0157 | 0.7703 ± 0.0138 |

**Table V. QC-HGT and external-model P2 test diagnostics, mean ± sample SD over five seeds. Higher Accuracy is better; lower FAR, ECE, and NLL are better.**

| Model | Test condition | Accuracy | Normal FAR | ECE | NLL |
| --- | --- | --- | --- | --- | --- |
| GNN-TAM-adapted [11] | Clean | 0.4743 ± 0.0564 | 0.8991 ± 0.1336 | 0.0854 ± 0.0197 | 1.5892 ± 0.1804 |
| GNN-TAM-adapted [11] | Seen Degradation | 0.4710 ± 0.0542 | 0.8985 ± 0.1293 | 0.0809 ± 0.0217 | 1.6220 ± 0.1769 |
| GNN-TAM-adapted [11] | Unseen Combination | 0.4671 ± 0.0534 | 0.9050 ± 0.1233 | 0.0824 ± 0.0177 | 1.6224 ± 0.1717 |
| LGF-MLTG-adapted [12] | Clean | 0.7007 ± 0.0206 | 0.7720 ± 0.1141 | 0.0562 ± 0.0191 | 0.8490 ± 0.0418 |
| LGF-MLTG-adapted [12] | Seen Degradation | 0.6954 ± 0.0250 | 0.7825 ± 0.1213 | 0.0633 ± 0.0187 | 0.8802 ± 0.0425 |
| LGF-MLTG-adapted [12] | Unseen Combination | 0.6925 ± 0.0234 | 0.7977 ± 0.1115 | 0.0644 ± 0.0208 | 0.8826 ± 0.0449 |
| Full QC-HGT (C input) | Clean | 0.7144 ± 0.0171 | 0.7528 ± 0.0955 | 0.0274 ± 0.0066 | 0.7147 ± 0.0199 |
| Full QC-HGT (C input) | Seen Degradation | 0.7094 ± 0.0180 | 0.7609 ± 0.0891 | 0.0251 ± 0.0064 | 0.7322 ± 0.0272 |
| Full QC-HGT (C input) | Unseen Combination | 0.7097 ± 0.0142 | 0.7673 ± 0.0720 | 0.0249 ± 0.0057 | 0.7301 ± 0.0222 |

The full model's clean Accuracy is 71.44%, while its clean Macro-F1 is 78.04%; these quantify different aspects of the class distribution and must not be interchanged. FAR is the fraction of truly normal windows classified as any fault by the multiclass argmax rule, not performance at a separately calibrated alarm threshold. Full-model clean FAR is 75.28%, compared with 70.55% for original-input A, 65.54% for native HGT, and 80.17% for the no-module QC control. Thus the full model improves false alarms relative to its no-module control, but not relative to A or native HGT. Its 76.73% FAR on unseen combinations remains a substantial limitation for monitoring applications. Adapted LGF-MLTG has P2 Accuracy 70.07%, 69.54%, and 69.25%, compared with QC-HGT 71.44%, 70.94%, and 70.97%. Its unseen FAR is 79.77%; neither system is ready for operational alarm use based on these results.

Figure 2 reports the validation class analysis separately from held-out testing. C improves mean validation F1 for all 21 classes relative to A; the largest changes include IDV7 (2.68% to 100.00%), IDV4 (8.84% to 97.84%), and IDV5 (24.43% to 98.55%). Normal, IDV3, IDV9, and IDV15 remain difficult. These class-specific numbers are validation diagnostics and are not substituted for held-out class scores.

![Class-level validation comparison](class_validation.png)

*Figure 2. Per-class validation F1, averaged across five seeds for A and C. This input-study diagnostic is distinct from the held-out metrics in Tables I, II, IV, and V.*

![Held-out noise and drift tests](test_robustness.png)

*Figure 3. P1 held-out Macro-F1 under increasing noise and drift. Points and error bars represent five-seed means and sample standard deviations. The comparison includes both external adaptations and shows protocol- and severity-dependent rankings; P1 average robustness is highest for adapted LGF-MLTG.*

The full model's mean predicted sensor reliability is 0.9936, 0.9931, and 0.9930 on P2 Clean, Seen Degradation, and Unseen Combination, respectively. These near-saturated averages include unaffected sensors and do not demonstrate selective damage identification. An affected-versus-unaffected sensor analysis remains outside the completed evaluation. Classification gains alone do not establish calibrated reliability estimation or causal interpretation of the consistency branch.

### E. Computational Cost and Evaluation Scope

**Table VI. P1 model size and training cost. Time includes validation and excludes held-out testing.**

| P1 model | Parameters | Mean training + validation (h) | Epochs, seeds 0–4 |
| --- | --- | --- | --- |
| CNN | 44,501 | 0.059 | 20/19/27/24/25 |
| GCN + fixed scale/ID | 34,501 | 0.082 | 30/30/30/30/30 |
| Native HGT + fixed scale/ID | 158,907 | 0.071 | 30/25/21/21/20 |
| GNN-TAM-adapted [11] | 1,108,057 | 0.060 | 23/15/27/19/30 |
| LGF-MLTG-adapted [12] | 327,453 | 0.060 | 24/28/18/18/22 |
| Full QC-HGT (C input) | 239,532 | 2.225 | 14/30/30/30/18 |

Full QC-HGT requires about 2.225 hours of training and validation per P1 seed, versus 0.071 hours for native HGT and 0.059 hours for CNN. The approximately 31.5-fold total-time ratio to native HGT depends on both implementation and actual epoch counts; it is not an inference-latency ratio. The input-C parameter overhead relative to input A is small (1.88%, Table III), but QC-HGT itself remains substantially more expensive than these baselines. Adapted GNN-TAM and LGF-MLTG require 0.060 and 0.060 hours per P1 seed, respectively. On P1, QC-HGT therefore takes longer to train while having lower average-robustness Macro-F1 than adapted LGF-MLTG. Shared sample and epoch caps do not equate FLOPs, and no equal-compute tuning study was performed. Inference latency and memory-normalized efficiency were not benchmarked.

The evaluation comprises 80 training/testing or existing-checkpoint evaluation tasks: 60 tasks for the input study, native baselines, and QC ablations, plus 20 external-model training runs with 240 scenario evaluations. Held-out evaluation followed each new training run. For reproducibility, an interrupted P2 native-HGT seed 2 was rerun from initialization with the unchanged configuration; seeds 3 and 4 then ran normally. Completed runs were retained and interrupted outputs archived. Saved records include selected windows, configuration/source fingerprints, fitted scalers, best checkpoints, and test predictions. Each seed is aggregated separately before computing sample standard deviations; standard deviations across severities are not averaged.

The evaluation includes CNN, GCN, native HGT, QC-HGT variants, GNN-TAM-adapted (2024), and LGF-MLTG-adapted (2026). Figure 4 compares their principal Macro-F1 endpoints. The comparison does not establish state-of-the-art performance: only two external adaptations were evaluated, LGF-MLTG is not an official-code reproduction, and the ranking changes between P1 and P2.

![External model test comparison](external_comparison.png)

*Figure 4. QC-HGT and two external adaptations on P1 Clean / Avg. Robustness and P2 Clean / Seen / Unseen. Error bars show five-seed sample SD; neither panel reports statistical significance.*

### F. Accuracy Comparison

Table VII complements the P1 Macro-F1 comparison with Accuracy. Under P1 clean testing, QC-HGT has Accuracy 0.6921 and adapted LGF-MLTG 0.6909, while their Macro-F1 ranking is reversed (0.7542 versus 0.7567). The selected class distribution makes these metrics non-interchangeable. Adapted LGF-MLTG has the higher P1 noise, drift, and average-robustness Accuracy, whereas QC-HGT has the higher clean, missingness, and time-shift means. P2 Accuracy is reported separately in Table V.

**Table VII. P1 held-out Accuracy, mean ± sample SD over five seeds. The aggregation rule is identical to Table I. Bold denotes the highest displayed mean.**

| Model | Clean | Noise | Missing | Drift | Time Shift | Avg. Robustness |
| --- | --- | --- | --- | --- | --- | --- |
| CNN | 0.5357 ± 0.0101 | 0.5325 ± 0.0094 | 0.5315 ± 0.0066 | 0.5287 ± 0.0120 | 0.5149 ± 0.0091 | 0.5278 ± 0.0083 |
| GCN + fixed scale/ID | 0.6101 ± 0.0145 | 0.5251 ± 0.0062 | 0.6106 ± 0.0135 | 0.5700 ± 0.0135 | 0.6112 ± 0.0132 | 0.5855 ± 0.0118 |
| Native HGT + fixed scale/ID | 0.6784 ± 0.0422 | 0.5551 ± 0.0278 | 0.6794 ± 0.0420 | 0.6451 ± 0.0398 | 0.6783 ± 0.0416 | 0.6475 ± 0.0383 |
| GNN-TAM-adapted [11] | 0.4345 ± 0.0515 | 0.3401 ± 0.0494 | 0.4224 ± 0.0538 | 0.4123 ± 0.0495 | 0.4327 ± 0.0528 | 0.4060 ± 0.0516 |
| LGF-MLTG-adapted [12] | 0.6909 ± 0.0216 | **0.6582 ± 0.0210** | 0.6902 ± 0.0239 | **0.6536 ± 0.0201** | 0.6895 ± 0.0238 | **0.6764 ± 0.0225** |
| Full QC-HGT (C input) | **0.6921 ± 0.0206** | 0.5718 ± 0.0135 | **0.6921 ± 0.0194** | 0.6461 ± 0.0305 | **0.6938 ± 0.0203** | 0.6592 ± 0.0183 |

### G. Limitations

Evidence is restricted to one simulated process dataset, synthetic degradation rules, and a small fixed window budget. The test set was held out during candidate selection, but broader datasets and real sensor failures remain untested. Matching sampled windows and graph inputs does not eliminate architecture, initialization, compute, and early-stopping differences. CNN uses a different temporal representation and normalization; the two external models use full fixed-scale temporal windows. GNN-TAM uses the shared optimizer and loss rather than its original training schedule and class weighting. LGF-MLTG includes declared implementation choices where its paper is incomplete. There was no comparable validation-search budget across architectures, so neither adaptation estimates each published model's best attainable performance. The full model's advantage is a descriptive mean comparison over five seeds; no significance test is claimed, and overlapping windows must not be treated as independent observations in future uncertainty analyses. Standalone modules fail to improve the no-module mean, severe noise/drift can reverse rankings, normal-condition FAR remains high, and QC-HGT has a substantial training-cost penalty. These constraints prevent claims of uniformly improved monitoring, calibrated sensor-health estimation, or deployment readiness.

## IV. Conclusions

QC-HGT combines a heterogeneous process graph with observable-input quality estimation and relation-conditioned consistency. The completed TEP experiments show that fixed training-set scaling and physical identities account for a large improvement over the original input. Under clean training, QC-HGT reaches clean Macro-F1 of 0.7542 ± 0.0276 and average robustness of 0.7161 ± 0.0254, below adapted LGF-MLTG on both endpoints (0.7567 ± 0.0113 and 0.7366 ± 0.0128). Under mixed-degradation training, QC-HGT achieves 0.7804 ± 0.0112, 0.7729 ± 0.0143, and 0.7748 ± 0.0108 on Clean, Seen Degradation, and Unseen Combination, exceeding adapted LGF-MLTG by 1.48–1.85 percentage points.

Same-backbone ablations isolate a smaller full-module improvement of approximately 1.3–1.4 points. Neither standalone module improves the no-module mean, so independent component benefits are not established. High false-alarm rates, severity-dependent rankings, and substantial training cost remain unresolved; adapted LGF-MLTG leads P1 average robustness and trains faster in this implementation. The findings are therefore conditional on the protocols, synthetic degradations, adaptation choices, and available budget. Broader author-verified comparisons, affected-sensor analyses, and practical safety-risk validation are necessary before drawing operational conclusions.

## References

[1] J. J. Downs and E. F. Vogel, “A plant-wide industrial process control problem,” Computers & Chemical Engineering, vol. 17, no. 3, pp. 245–255, 1993. doi: 10.1016/0098-1354(93)80018-I.

[2] D. Wu and J. Zhao, “Process topology convolutional network model for chemical process fault diagnosis,” Process Safety and Environmental Protection, vol. 150, pp. 93–109, 2021. doi: 10.1016/j.psep.2021.03.052.

[3] M. Jia, J. Hu, Y. Liu, Z. Gao, and Y. Yao, “Topology-guided graph learning for process fault diagnosis,” Industrial & Engineering Chemistry Research, vol. 62, no. 7, pp. 3238–3248, 2023. doi: 10.1021/acs.iecr.2c03628.

[4] H. Taguchi, X. Liu, and T. Murata, “Graph convolutional networks for graphs containing missing features,” Future Generation Computer Systems, vol. 117, pp. 155–168, 2021. doi: 10.1016/j.future.2020.11.016.

[5] S. J. Qin, “Statistical process monitoring: Basics and beyond,” Journal of Chemometrics, vol. 17, nos. 8–9, pp. 480–502, 2003. doi: 10.1002/cem.800.

[6] T. N. Kipf and M. Welling, “Semi-supervised classification with graph convolutional networks,” ICLR, 2017. arXiv:1609.02907.

[7] P. Veličković et al., “Graph attention networks,” ICLR, 2018. OpenReview: rJXMpikCZ.

[8] M. Schlichtkrull et al., “Modeling relational data with graph convolutional networks,” ESWC, pp. 593–607, 2018. doi: 10.1007/978-3-319-93417-4_38.

[9] Z. Hu, Y. Dong, K. Wang, and Y. Sun, “Heterogeneous graph transformer,” The Web Conference, pp. 2704–2710, 2020. doi: 10.1145/3366423.3380027.

[10] C. A. Rieth, B. D. Amsel, R. Tran, and M. B. Cook, “Additional Tennessee Eastman Process Simulation Data for Anomaly Detection Evaluation,” Harvard Dataverse, version 1.0, 2017. doi: 10.7910/DVN/6C3JR1.


[11] A. Kovalenko, V. Pozdnyakov, and I. Makarov, “Graph neural networks with trainable adjacency matrices for fault diagnosis on multivariate sensor data,” IEEE Access, vol. 12, pp. 152860–152872, 2024. [doi: 10.1109/ACCESS.2024.3481331](https://doi.org/10.1109/ACCESS.2024.3481331). [Official code](https://github.com/AIRI-Institute/gnn-tam/tree/ddbe6af03b69677a8bf7084895dbdadeaa22cb57).

[12] B. Aryal, G. Modekwe, and Q. Lu, “Multi-Level Temporal Graph Networks with Local-Global Fusion for Industrial Fault Diagnosis,” arXiv:2604.18765v1, 2026. [Versioned preprint](https://arxiv.org/html/2604.18765v1).
