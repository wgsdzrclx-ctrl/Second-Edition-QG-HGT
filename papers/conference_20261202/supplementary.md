# Supplementary Material: Graph Learning with Quality and Consistency Awareness for Safety Risk Identification

Wu Zhou, Yuxiang Wang, Jisheng Qin*, Zijie Liu and Ruibing Zhao<br>
School of Artificial Intelligence, Chuzhou University, Chuzhou, Anhui, China<br>
Corresponding author: jisheng.qin@chzu.edu.cn

## I. Graph and Implementation Details

This supplement contains implementation and diagnostic details supporting the main paper. All experimental values are taken from the 29 November 2026 review. Moving them out of the main text changes their presentation, not their evaluation status. Reference numbers follow the main paper.

**Table S1. Fixed process-graph relations. The graph contains 58 nodes and 480 directed edges.**

| Relation | Directed endpoints | Reverse handling |
| --- | --- | --- |
| monitors | Sensor → Process Unit | monitored_by |
| controls | Actuator → Process Unit | controlled_by |
| flows_to | Process Unit → Process Unit | None |
| co_monitors | Sensor → Sensor | Both directions |
| monitored_by | Process Unit → Sensor | Reverse of monitors |
| controlled_by | Process Unit → Actuator | Reverse of controls |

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

| Group | Representation | Accuracy | Macro-F1 | Parameters | Mean time (h) |
| --- | --- | --- | --- | ---: | ---: |
| A | Original statistics + input LayerNorm | .4641 ± .0201 | .4426 ± .0219 | 235,110 | 2.73 |
| B | Fixed scaling, no input LayerNorm | .7427 ± .0093 | .7449 ± .0086 | 235,068 | 2.40 |
| C | B + physical identities | **.7700 ± .0095** | **.7740 ± .0100** | 239,532 | 2.65 |
| D | C + shared TCN | .7696 ± .0185 | .7715 ± .0191 | 249,100 | 3.51 |

B improves on A by 30.23 percentage points in validation Macro-F1; C improves on B by 2.92 points, with positive differences in all five paired seeds. The A→B comparison changes scaling and input LayerNorm jointly. C improves on A by 33.15 points, while seed SD decreases from 2.19 to 1.00 points. Its parameter increase is 1.88%. Mean time per epoch is approximately 327.8 s for A and 328.5 s for C.

D improves over C for three seeds and decreases for two, giving a mean difference of −0.25 points. Its mean time per epoch is 464.5 s, about 41.4% higher than C. Actual epoch counts are A: 30/30/30/30/30; B: 30/23/24/30/24; C: 30/30/25/30/30; and D: 30/16/30/30/30. These validation results motivated selecting C before testing. No test-based reselection was performed.

![Five-seed validation comparison](input_validation.png)

*Figure S1. P2 validation Macro-F1 for the four input variants. Dots show seeds; bars and error bars show means and sample SD. These are validation diagnostics.*

C improves mean validation F1 for all 21 classes relative to A. Large changes include IDV7 (2.68% to 100.00%), IDV4 (8.84% to 97.84%), and IDV5 (24.43% to 98.55%). Normal, IDV3, IDV9, and IDV15 remain difficult. These numbers are not substituted for held-out class scores.

![Class-level validation comparison](class_validation.png)

*Figure S2. Mean per-class validation F1 across five seeds for A and C.*

## IV. Full Diagnostic and Accuracy Results

**Table S3. All P2 test diagnostics, mean ± sample SD. Higher Accuracy and lower FAR, ECE, and NLL are better.**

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

QC-HGT's clean Accuracy is 71.44%, whereas its clean Macro-F1 is 78.04%. On unseen combinations, its Accuracy is 70.97% and FAR is 76.73%, compared with 69.25% and 79.77% for adapted LGF-MLTG. High false-alarm rates remain a practical limitation despite better class discrimination and lower calibration metrics.

Mean predicted sensor reliability is 0.9936, 0.9931, and 0.9930 on P2 Clean, Seen Degradation, and Unseen Combination. These averages include unaffected sensors and do not establish selective damage identification. An affected-versus-unaffected analysis remains outstanding. The learned consistency score is a compatibility signal, not a causal effect or a sensor-health measurement.

**Table S4. P1 held-out Accuracy, mean ± sample SD. Aggregation follows main-paper Table I; bold marks the highest displayed mean.**

| Model | Clean | Noise | Missing | Drift | Time Shift | Avg. Robustness |
| --- | --- | --- | --- | --- | --- | --- |
| CNN | 0.5357 ± 0.0101 | 0.5325 ± 0.0094 | 0.5315 ± 0.0066 | 0.5287 ± 0.0120 | 0.5149 ± 0.0091 | 0.5278 ± 0.0083 |
| GCN + fixed scale/ID | 0.6101 ± 0.0145 | 0.5251 ± 0.0062 | 0.6106 ± 0.0135 | 0.5700 ± 0.0135 | 0.6112 ± 0.0132 | 0.5855 ± 0.0118 |
| Native HGT + fixed scale/ID | 0.6784 ± 0.0422 | 0.5551 ± 0.0278 | 0.6794 ± 0.0420 | 0.6451 ± 0.0398 | 0.6783 ± 0.0416 | 0.6475 ± 0.0383 |
| GNN-TAM-adapted [11] | 0.4345 ± 0.0515 | 0.3401 ± 0.0494 | 0.4224 ± 0.0538 | 0.4123 ± 0.0495 | 0.4327 ± 0.0528 | 0.4060 ± 0.0516 |
| LGF-MLTG-adapted [12] | 0.6909 ± 0.0216 | **0.6582 ± 0.0210** | 0.6902 ± 0.0239 | **0.6536 ± 0.0201** | 0.6895 ± 0.0238 | **0.6764 ± 0.0225** |
| Full QC-HGT (C input) | **0.6921 ± 0.0206** | 0.5718 ± 0.0135 | **0.6921 ± 0.0194** | 0.6461 ± 0.0305 | **0.6938 ± 0.0203** | 0.6592 ± 0.0183 |

Under P1 clean testing, QC-HGT has Accuracy 0.6921 and adapted LGF-MLTG 0.6909, while their Macro-F1 ranking is reversed (0.7542 versus 0.7567). Adapted LGF-MLTG has higher Noise, Drift, and Avg. Robustness Accuracy, whereas QC-HGT has higher Clean, Missing, and Time Shift means. At noise strength 0.4, CNN Macro-F1 is 0.5716 versus QC-HGT 0.5084; at drift strength 0.01, native HGT scores 0.6420 versus QC-HGT 0.6309. These reversals qualify aggregate robustness comparisons.

![External model test comparison](external_comparison.png)

*Figure S3. QC-HGT and external adaptations on principal P1/P2 Macro-F1 endpoints. Error bars show five-seed sample SD. This figure summarizes the main-paper tables rather than an additional experiment.*
