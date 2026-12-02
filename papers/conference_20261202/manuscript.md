# Graph Learning with Quality and Consistency Awareness for Safety Risk Identification

Wu Zhou, Yuxiang Wang, Jisheng Qin*, Zijie Liu and Ruibing Zhao<br>
School of Artificial Intelligence, Chuzhou University, Chuzhou, Anhui, China<br>
Corresponding author: jisheng.qin@chzu.edu.cn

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

**Table I. P1 test Macro-F1, mean ± sample SD. Bold marks the highest displayed mean.**

| Model | Clean | Noise | Missing | Drift | Time Shift | Avg. Robustness |
| --- | --- | --- | --- | --- | --- | --- |
| CNN | 0.5816 ± 0.0102 | 0.5770 ± 0.0091 | 0.5754 ± 0.0110 | 0.5728 ± 0.0134 | 0.5513 ± 0.0130 | 0.5704 ± 0.0112 |
| GCN + fixed scale/ID | 0.6369 ± 0.0171 | 0.5456 ± 0.0119 | 0.6368 ± 0.0173 | 0.5986 ± 0.0162 | 0.6379 ± 0.0160 | 0.6111 ± 0.0155 |
| Native HGT + fixed scale/ID | 0.7366 ± 0.0303 | 0.5911 ± 0.0247 | 0.7372 ± 0.0302 | 0.6955 ± 0.0373 | 0.7367 ± 0.0299 | 0.6996 ± 0.0301 |
| GNN-TAM-adapted [11] | 0.4593 ± 0.0633 | 0.3461 ± 0.0560 | 0.4451 ± 0.0662 | 0.4251 ± 0.0561 | 0.4576 ± 0.0648 | 0.4238 ± 0.0613 |
| LGF-MLTG-adapted [12] | **0.7567 ± 0.0113** | **0.7130 ± 0.0142** | **0.7550 ± 0.0132** | **0.7059 ± 0.0124** | 0.7541 ± 0.0118 | **0.7366 ± 0.0128** |
| Full QC-HGT (C input) | 0.7542 ± 0.0276 | 0.6182 ± 0.0181 | 0.7540 ± 0.0270 | 0.6990 ± 0.0331 | **0.7552 ± 0.0275** | 0.7161 ± 0.0254 |

QC-HGT reaches P1 clean Macro-F1 of 0.7542 and average robustness of 0.7161 (Table I), improving over native HGT by 1.76 and 1.65 percentage points. Adapted LGF-MLTG leads both endpoints at 0.7567 and 0.7366 and is stronger under noise. QC-HGT has the highest mean on Time Shift. Figure 1 shows how rankings change with severity: the aggregate advantage over a baseline does not hold at every noise or drift strength.

![Held-out noise and drift tests](test_robustness.png)

*Figure 1. P1 held-out Macro-F1 across noise and drift strengths. Error bars show five-seed sample standard deviations; all values are test results.*

**Table II. P2 test Macro-F1, mean ± sample SD. Only the QC-backbone rows are module ablations. Bold marks the highest displayed mean.**

| Model | Clean | Seen Degradation | Unseen Combination |
| --- | --- | --- | --- |
| Native HGT + fixed scale/ID | 0.7495 ± 0.0293 | 0.7407 ± 0.0282 | 0.7416 ± 0.0304 |
| GNN-TAM-adapted [11] | 0.5137 ± 0.0520 | 0.5062 ± 0.0497 | 0.5022 ± 0.0482 |
| LGF-MLTG-adapted [12] | 0.7655 ± 0.0135 | 0.7581 ± 0.0181 | 0.7563 ± 0.0177 |
| QC backbone, no modules | 0.7665 ± 0.0221 | 0.7590 ± 0.0230 | 0.7614 ± 0.0231 |
| QC backbone + Quality only | 0.7626 ± 0.0228 | 0.7560 ± 0.0220 | 0.7542 ± 0.0223 |
| QC backbone + Consistency only | 0.7578 ± 0.0368 | 0.7486 ± 0.0410 | 0.7513 ± 0.0431 |
| Full QC-HGT (C input) | **0.7804 ± 0.0112** | **0.7729 ± 0.0143** | **0.7748 ± 0.0108** |

Under P2 (Table II), QC-HGT has the highest reported mean in all three conditions. Its margins over adapted LGF-MLTG are 1.49, 1.48, and 1.85 percentage points on Clean, Seen Degradation, and Unseen Combination. The lower GNN-TAM-adapted means describe this shared-budget adaptation rather than its best attainable performance.

The same-backbone rows isolate a smaller contribution from the QC modules: the full model exceeds the no-module control by 1.39, 1.39, and 1.34 points. The corresponding paired-seed comparisons favor the full model in four, five, and four of five seeds. Either branch alone has a lower mean than the no-module control. These results favor the full configuration; they do not establish an independent benefit from either branch or demonstrate a synergistic interaction.

### C. Input Representation

The input study uses four cumulative variants: A, original statistics with input LayerNorm; B, fixed scaling without that LayerNorm; C, B plus physical identities; and D, C plus a shared temporal encoder. All retain both QC modules. Validation selected C before testing: its Macro-F1 is 0.7740 ± 0.0100, compared with 0.4426 ± 0.0219 for A, 0.7449 ± 0.0086 for B, and 0.7715 ± 0.0191 for D. Full validation and per-class results are provided in Table S2 and Figures S1–S2.

**Table III. P2 input-study test Macro-F1, mean ± sample SD. All variants retain both QC modules.**

| Input variant | Clean | Seen Degradation | Unseen Combination |
| --- | --- | --- | --- |
| A | 0.4544 ± 0.0235 | 0.4480 ± 0.0192 | 0.4444 ± 0.0208 |
| B | 0.7474 ± 0.0054 | 0.7440 ± 0.0050 | 0.7437 ± 0.0050 |
| C | 0.7804 ± 0.0112 | 0.7729 ± 0.0143 | 0.7748 ± 0.0108 |
| D | 0.7753 ± 0.0108 | 0.7714 ± 0.0157 | 0.7703 ± 0.0138 |

Table III confirms the representation gain on held-out data. C exceeds A by 32.61–33.04 percentage points across P2 conditions, whereas the joint-module increment in Table II is approximately 1.3–1.4 points. Most of the input gain appears in A→B, which changes scaling and LayerNorm together; those effects are not isolated. Adding identities in B→C further improves performance, while D does not exceed C on any mean test endpoint. C adds only 1.88% parameters relative to A. These controls distinguish representation quality from module contribution.

### D. Prediction Quality and Computational Cost

**Table IV. P2 unseen-combination diagnostics, mean ± sample SD. Higher Accuracy and lower FAR, ECE, and NLL are better.**

| Model | Test condition | Accuracy | Normal FAR | ECE | NLL |
| --- | --- | --- | --- | --- | --- |
| GNN-TAM-adapted [11] | Unseen Combination | 0.4671 ± 0.0534 | 0.9050 ± 0.1233 | 0.0824 ± 0.0177 | 1.6224 ± 0.1717 |
| LGF-MLTG-adapted [12] | Unseen Combination | 0.6925 ± 0.0234 | 0.7977 ± 0.1115 | 0.0644 ± 0.0208 | 0.8826 ± 0.0449 |
| Full QC-HGT (C input) | Unseen Combination | 0.7097 ± 0.0142 | 0.7673 ± 0.0720 | 0.0249 ± 0.0057 | 0.7301 ± 0.0222 |

The P2 unseen-combination diagnostics in Table IV show higher Accuracy and lower ECE and NLL for QC-HGT than for both external adaptations. This supports better classification probabilities under the evaluated protocol. FAR, however, remains high: 76.73% of truly normal windows are classified as faults by the multiclass argmax rule. On Clean, QC-HGT's FAR is 75.28%, compared with 65.54% for native HGT, 70.55% for input A, and 80.17% for the no-module QC control. Thus classification gains do not translate into a consistent advantage in false alarms. Table S3 gives all P2 conditions; Table S4 reports P1 Accuracy separately from Macro-F1.

**Table V. P1 model size and measured training cost, including validation.**

| P1 model | Parameters | Mean training + validation (h) | Epochs, seeds 0–4 |
| --- | --- | --- | --- |
| CNN | 44,501 | 0.059 | 20/19/27/24/25 |
| GCN + fixed scale/ID | 34,501 | 0.082 | 30/30/30/30/30 |
| Native HGT + fixed scale/ID | 158,907 | 0.071 | 30/25/21/21/20 |
| GNN-TAM-adapted [11] | 1,108,057 | 0.060 | 23/15/27/19/30 |
| LGF-MLTG-adapted [12] | 327,453 | 0.060 | 24/28/18/18/22 |
| Full QC-HGT (C input) | 239,532 | 2.225 | 14/30/30/30/18 |

Table V reports measured P1 training and validation cost. QC-HGT has fewer parameters than the two external adaptations, but requires 2.225 hours per seed, compared with approximately 0.060 hours for either adaptation and 0.071 hours for native HGT. Its total-time ratio to native HGT is about 31.5. Parameter count alone therefore does not explain practical cost. These measurements include validation and reflect actual early stopping; inference latency, FLOPs, and peak memory were not benchmarked.

The evaluation is limited to one simulated process, synthetic degradations, and a fixed window budget. External architectures did not receive comparable hyperparameter searches, and the LGF-MLTG implementation includes declared choices. Mean sensor reliability remains near 0.993 across P2 conditions; affected-versus-unaffected sensor discrimination has not been established. Together with the high FAR and training cost, these findings identify the next validation priorities: selective quality estimation, efficient inference, and reliable alarm decisions.

## IV. Conclusions

QC-HGT separates observation quality from relation compatibility and combines both signals in heterogeneous process-graph attention. Five-seed TEP experiments show that the complete configuration improves P2 Macro-F1 over the evaluated baselines, including a 1.85-point margin over adapted LGF-MLTG on unseen degradation combinations. Controlled comparisons attribute the larger gains to the input representation and a smaller 1.34–1.39-point increment to the joint modules. Adapted LGF-MLTG remains stronger in P1 average robustness. These gains come with substantial training cost and persistent false alarms. Future work should test sensor-level reliability and reduce these costs before extending the method to practical monitoring.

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
