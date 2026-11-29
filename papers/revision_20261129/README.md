# 外部模型对比完成版论文（2026-11-29）

本版在 2026-11-20 稿的基础上加入全部 20 次外部模型训练和测试，使用原有 60 项与新增 20 项实验结果；旧稿保留。

- [PDF 论文](manuscript.pdf)
- [Word 可编辑论文](manuscript.docx)
- [Markdown 源稿](manuscript.md)
- [HTML 预览](manuscript.html)

当前为英文单栏审阅稿，尚未套用最终投稿模板。

## 主要更新

1. 表 I（P1 Macro-F1）与表 II（P2 Macro-F1）加入 GNN-TAM-adapted 和 LGF-MLTG-adapted；按每列真实最高均值重新加粗。表 II 明确区分外部比较与同骨干模块消融。
2. 表 V 扩展为三个模型的 P2 Accuracy / FAR / ECE / NLL；新增表 VII，单独报告 P1 Accuracy。Macro-F1 没有被改称准确率。
3. 表 VI 补充参数量和训练耗时；图 3 扩展噪声/漂移曲线，新增图 4 展示外部对比。图 1、图 2 仍为历史输入研究的验证集图。
4. 同步修正摘要、引言贡献、分析和结论：LGF-MLTG 适配版 P1 平均鲁棒性 Macro-F1 为 **0.7366 ± 0.0128**，高于 QC-HGT 的 **0.7161 ± 0.0254**。P2 下 QC-HGT 的三个 Macro-F1 均值则高出 LGF-MLTG 适配版 **1.49 / 1.48 / 1.85 个百分点**。不能声称所有协议全面领先。
5. 说明适配限制：GNN-TAM 使用固定提交的官方架构，但训练协议与原文不同；LGF-MLTG 是按论文实现的适配版，未经过原作者验证。所有比较使用共同窗口预算，不能等同于相同 FLOPs 或各方法的最佳可达性能。
6. 保留正常工况 FAR 高、单模块消融未提高均值、运行成本高等限制；没有依据五种子均值宣称统计显著或达到 SOTA。

## 数值与证据

- [完整精度汇总与源结果 SHA256](verified_tables.json)
- [表格 CSV](verified_tables.csv)
- [独立数值复核报告](independent_audit.json)
- [文档检查报告](verification.json)
- [实验方案及复现限制](../../docs/recent_comparison_20261128.md)

独立复核检查 80 份结果记录，确认原有 60 份未变；校验 20 个新增 checkpoint；从 240 份预测重新计算 Accuracy、Macro-F1 和 FAR，并核对与 QC-HGT 对应的标签、run ID、窗口终点及选择清单；独立重算 285 项汇总的均值/样本标准差。所有种子为 0–4，标准差 ddof=1。

表 III、表 IV 和输入研究原有内容保留；其原始完整精度记录见 [11 月 20 日数据文件](../revision_20261120/verified_tables.json)。新图表均来自实测结果，没有插入原文论文分数。

## 再生成

在仓库根目录执行：

```bash
MPLCONFIGDIR=/tmp/qchgt_mpl .venv/bin/python papers/revision_20261129/update_manuscript.py
.venv/bin/python papers/revision_20261129/audit_results.py
.venv/bin/python papers/revision_20261129/render_manuscript.py
.venv/bin/python papers/revision_20261129/verify_documents.py
```

正文由生成脚本维护；手动修改 Markdown 后再次生成会覆盖修改，因此应同步编辑生成脚本。渲染脚本使用本机 LibreOffice，并将图片嵌入 Word。
