# Quantum Medical Insurance Cost Prediction | 量子医疗保险费用预测

A variational-quantum-circuit (VQC) regression solution for **predicting individual annual medical-insurance charges**, built with [pyVQNet](https://vqnet20-tutorial.readthedocs.io/) (OriginQ). Submitted to the **CIC "Wukong Cup" Quantum Computing Programming Competition (悟空杯)**.

基于 pyVQNet 变分量子线路（VQC）的**医疗保险年度费用预测**回归方案，参赛于 **CIC 悟空杯量子计算编程比赛**。

---

## Problem | 赛题

Predict an individual's annual medical-insurance **charges** from 6 features: age, sex, BMI, number of children, smoker, region.

- Training set: 1070 samples; Test set: 265 samples
- Core challenge: heterogeneous, heavy-tailed target → a single regressor fits the whole range poorly.

根据 年龄/性别/BMI/子女数/是否吸烟/地区 预测个人年度医疗费用（charges）。数据异质、长尾，单一回归器难以全段拟合。

## Approach | 方法

A **classify-then-regress** quantum pipeline:

1. **Group the target** — KMeans/decision-tree partitions samples by charge level (low-/high-cost groups), with resampling to balance groups.
2. **Per-group VQC regression** — each group is fit by its own variational quantum circuit:
   - **6 qubits**, **5 variational layers**, `2n` trainable params per layer
   - **Angle encoding** of normalized features into single-qubit rotations
   - **Full entanglement** (CNOT + CZ) for high-order feature interactions
   - Measure the first 3 qubits in the Z basis → single classical linear head
3. **Route at inference** — a classifier assigns each test sample to a group, then the matching VQC predicts.

This per-class strategy raises training R² from ~0.81 (single VQC) to ~0.94.

## Results | 结果

| Model | Train R² | Val R² | Test R² |
|-------|---------|--------|---------|
| Single VQC | 0.8055 | 0.8468 | 0.8368 |
| **Classification + per-group VQC (final)** | **0.9445** | 0.8280 | **0.8421** |

> ✅ **Reproducibility verified**: re-run from this repo on the original pyVQNet environment, the pipeline runs end-to-end and reproduces **Test R² ≈ 0.84**.

详细方法、量子线路图与实验分析见 [`paper/`](paper/) 中的论文。

## Repository layout | 目录结构
```
.
├── src/
│   ├── quantum_vqc_regression.py   # 最终模型：分类 + 分组 VQC 回归
│   └── preprocess.py               # 数据预处理 (生成 *_preprocessed.csv)
├── data/
│   ├── train.csv / test.csv                    # 原始数据
│   └── train_preprocessed.csv / test_preprocessed.csv
├── paper/                          # 论文 (DOCX)
├── problem/                        # 赛题说明
├── requirements.txt
└── README.md
```

## How to run | 运行方法
```bash
pip install -r requirements.txt        # needs Python 3.10–3.12 for pyvqnet wheels
python src/quantum_vqc_regression.py   # run from the repo root (reads data/)
```
> `pyvqnet` (OriginQ VQNet) provides the quantum primitives. Run **from the repository root** so the relative `data/` paths resolve. Preprocessed CSVs are included; regenerate them with `python src/preprocess.py`.

## Usage Terms | 使用须知

Copyright © 2026 Zongyuan Ge (葛宗源). **All rights reserved.**

This repository (code, data, and paper) is published for portfolio and reference purposes only.

> **Any commercial use or academic / research use of this project requires prior authorization from the author.**
> 任何将本项目（代码／数据／论文）用于**商业用途或科研用途**的行为，**必须事先获得作者本人授权**。

If you would like to use this work for such purposes, please contact the author by email first to obtain permission.
如需上述用途，请先邮件联系作者获得许可：

📧 **gezongyuan876@gmail.com**
