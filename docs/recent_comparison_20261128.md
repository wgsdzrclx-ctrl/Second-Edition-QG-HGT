# 外部模型对比实验（2026-11-28）

## 目的与范围

补充现有 QC-HGT 论文的外部模型比较。本轮为两个模型、P1/P2 两个协议、种子 0–4，共 20 次独立训练和对应测试。原先完成的 60 项实验及论文快照保持为独立证据。这里的结果比较完整模型配置，不是相同输入编码器下的架构消融，也不预先声称达到 SOTA。

| 模型 | 实现依据 | 必须披露的适配 |
| --- | --- | --- |
| GNN-TAM（2024） | [IEEE Access 论文](https://doi.org/10.1109/ACCESS.2024.3481331)及 [作者代码](https://github.com/AIRI-Institute/gnn-tam/tree/ddbe6af03b69677a8bf7084895dbdadeaa22cb57) | 官方代码架构；改为本项目的 52 变量、30 步窗口、21 类和共同训练协议 |
| LGF-MLTG（2026） | [arXiv:2604.18765v1](https://arxiv.org/html/2604.18765v1) | 按论文实现，未找到官方代码；不是作者确认的复现，未明确给出的参数固定记录于 YAML |

2024 年的 GNN-TAM 是近期可复现参照，不能称为最新模型。2026 年的 LGF-MLTG 是本轮较新的方法参照。TEP-ASTGCN 与 LSTM-GatedTAG 未列入本轮执行矩阵；后续如补充，应另行冻结实现、配置和预算。

## 实现和来源

GNN-TAM 的 `gnn.py`、`gsl.py`、`common_types.py` 固定于提交 `ddbe6af03b69677a8bf7084895dbdadeaa22cb57`，保留 MIT LICENSE。只有 `gnn.py` 的两个导入改为相对导入。使用官方训练入口默认的 directed 邻接学习、1 个 GNN、1024 隐藏维、alpha=0.1、不截断 top-k，保留节点 BatchNorm、两层图卷积、最小值池化和跳接读出。额外节点数明确设为 0，因为官方模型对 `None` 直接相加会报错。未启用官方代码里其他未验证的图结构分支。

LGF-MLTG 对应论文式 (4)–(17) 和 Algorithm 1：窗口 Pearson 相关图、共享单向 LSTM、两层 GraphSAGE、软聚类池化、池化后一层 GraphSAGE、原节点与池化节点展平后融合分类。相关阈值 0.5、8 个聚类取自论文。训练使用交叉熵加 DiffPool 风格辅助损失。

论文未完整给出实现细节，以下是**本项目固定的实现选择**，不是作者参数：LSTM/图隐藏维 64，局部 MLP 32，分类隐藏维 128，无 dropout，单次 52→8 池化，辅助损失权重 0.1；池化损失为每图 Frobenius 链接重构误差除以节点数平方，再加平均分配熵。GraphSAGE 根据式 (12) 对非自身邻居的非零支持做无权均值；有符号 Pearson 权重保留于图粗化和重构损失。粗化图使用同一邻居均值规则。缺失值采用共同的训练均值填补，Pearson 图在填补后计算。结果应标为 **LGF-MLTG-adapted (paper-based)**。

## 公平比较约束

- 继承现有 `configs/input_ablation.yaml` 的 C 配置、数据版本、run 划分、窗口采样和退化生成规则；每个新运行核对 QC-HGT 同协议同种子的配置、训练/验证窗口、原始观测指纹和训练集 scaler。
- 窗口长 30；Normal + IDV1–20 共 21 类；每种子最多 5000 训练窗口、2000 验证窗口、每个测试场景 2000 窗口；同一场景测试窗口指纹必须一致。
- AdamW，学习率 0.001，weight decay 0.0001，batch 128，最多 30 epoch，梯度裁剪 5，验证 Macro-F1 早停（patience=5，min_delta=0.0001）。不使用官方训练入口原本的优化器调度/类别加权，不声称复现其原文成绩。
- 新模型输入为 52 变量的完整时间窗口，使用与 C 相同的训练集固定标准化；无效观测填为标准化后的 0。QC-HGT 使用七项统计特征和物理 ID。两者是不同输入编码器的完整系统比较，不能归因为单一图架构优势。
- 新模型不读取 QC 的质量监督、单位节点或过程图边；LGF 的标签仅用于分类损失，不进入预测特征。LGF 保留自身池化辅助损失。
- 新模型参数量、实际 epoch 和训练耗时单独保存；同样的样本/epoch 上限不等于同等 FLOPs。配置在测试前冻结，不根据测试表现选择宽度、权重、种子或停止点。

## 输出与统计

运行目录：`results/recent_comparison_20261128/<protocol>/<model>/seed_<n>/`。保存 manifest、scaler、最佳 checkpoint、训练历史、每场景预测和测试指标。控制目录：`artifacts/experiments/recent_comparison_20261128/`，包含预检报告、冻结源码哈希、计划、状态、逐运行日志和自动汇总。

同时报告 Accuracy 与 Macro-F1，并保留 FAR/ECE/NLL。二者不能互称“准确率”。五个种子全部完成后才生成该模型的最终均值和样本标准差（ddof=1）。P1 先在每个种子内部对强度求均值；Missing 包含随机与连续缺失各四个条件；Avg. Robustness 对噪声、随机缺失、连续缺失、漂移、时间偏移五个子类等权，排除 Clean。P2 使用 Clean / Seen Degradation / Unseen Combination。

`comparison_summary.json` 和 `comparison_tables.csv` 在每个训练及测试任务完成后更新；同时记录外部模型减 QC-HGT 的配对种子差值，不宣称统计显著性。原始已完成结果不被新实验覆盖。论文更新应等待完整五种子结果。

## 运行和恢复

```bash
# 预检必须在两个协议上分别通过，且源码没有变化
bash run_local.sh scripts/run_recent_comparison.py preflight --kind gnn_tam --protocol protocol_1 --execute
bash run_local.sh scripts/run_recent_comparison.py preflight --kind lgf_mltg --protocol protocol_1 --execute
bash run_local.sh scripts/run_recent_comparison.py preflight --kind gnn_tam --protocol protocol_2 --execute
bash run_local.sh scripts/run_recent_comparison.py preflight --kind lgf_mltg --protocol protocol_2 --execute

# 单个串行队列；重复启动会被文件锁阻止
bash run_local.sh -u scripts/recent_comparison_queue.py run --execute
bash run_local.sh scripts/recent_comparison_queue.py status
bash run_local.sh scripts/recent_comparison_queue.py summary
```

运行顺序按种子交错覆盖两个协议和模型。队列每 30 秒写心跳；源码/配置变化时停止；开始下一项要求至少 1 GiB 空闲，运行中低于 512 MiB 则停止。中断后使用同一队列命令恢复：完整任务验证 checkpoint 后跳过，训练完成但测试未完成的继续测试，训练未完成的移入 `interrupted/`，并从相同种子初始化重跑。该恢复不等于从中断 epoch 精确续训。断电/重启后需要重新启动队列；没有安装系统开机服务。
