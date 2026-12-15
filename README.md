# protein-atlas

给零样本蛋白适应度打分做体检：ESM-2 在 84 个公开测定上到底能给什么，什么时候给不了。

![summary](reports/summary.png)

## 核心数字

84 个 ProteinGym 测定，ESM-2 650M，逐位点掩码打分：

| 指标 | 中位数 | p10 | p90 |
|---|---|---|---|
| Spearman（排序） | **0.466** | 0.038 | 0.652 |
| top-10% 命中率 | **0.175** | 0.078 | 0.316 |

随机挑前 10% 的命中率是 0.10。

分布两端比中位数更有信息量：

- **18/84** 个测定的 Spearman 低于 0.2，排序基本等于随机
- **13/84** 个测定的 top-10% 命中率低于 0.10，比随机还差
- **13/84** 个测定高于 0.6，排序可信

换句话说：五个测定里有一个，你按 ESM 排序挑突变，和闭眼挑没有区别。

## 分桶结果

按突变阶数切，每测定先算再取中位数：

| 阶数桶 | 测定数 | 中位数 Spearman |
|---|---|---|
| 1 个位点 | 84 | 0.469 |
| 2 个位点 | 11 | 0.321 |
| 3–5 个位点 | 5 | 0.316 |
| 6+ 个位点 | 4 | 0.273 |

单点明显好，多点之后基本持平。**但 6+ 只有 4 个测定，这一行不可靠。**

序列长度和位点位置两个维度也试过，都没有单调趋势（见 docs/03_实验.md）。

## 两个打分器的对比

| 指标 | ESM-2 650M | ESM-2 35M |
|---|---|---|
| Spearman 中位 | **0.465** | 0.282 |
| top-10% 命中 | **0.187** | 0.153 |

650M 在 58/84 个测定上更好。如果每个测定都选最好的那个，平均命中 0.197——只比固定用 650M 高 0.010。

所以**不做多打分器路由**：增益在噪声范围内，也没有可观测信号能提前判断该换谁。

## 怎么用

```bash
pip install -r requirements.txt   # numpy pandas scipy
PYTHONPATH=src python -m proteinatlas demo
```

demo 用打包好的 1,600 条突变（CAPSD_AAV2S，四个阶数桶各 400 条），离线跑，一秒出结果。

对自己的测定做体检，需要一批已经测过的突变：

```bash
PYTHONPATH=src python -m proteinatlas describe --scored reports/scored_all
```

每行一个测定：样本数、Spearman、top-10% 命中率。

要打分新数据：

```bash
PYTHONPATH=src python -m proteinatlas map \
  --spec data/assays.json --cache data/cache \
  --model-dir /path/to/esm2-650m --scored-dir reports/scored --out reports/map.json
```

## 这个工具不能做什么

**不能在没有标签的情况下预测可靠性。** 我们试过按长度、阶数、位点位置分桶，三个维度的中位数都没拉开——桶间差异小于测定间方差。

所以 `describe` 需要你已经有一批测过的突变。没有标签，这套东西给不了答案。这一点比任何基准分数都重要。

## 已知的近似

- 多位点突变用各位点 log-ratio 相加，忽略位点间交互
- 超过 1022 残基的序列被截断（84 个测定里有 2 个）
- 置信区间按突变 bootstrap，同一蛋白的突变不独立，区间偏窄

## 目录

```
src/proteinatlas/   data / buckets / metrics / scorers / router / cli
scripts/            assay_stats.py, make_report.py
docs/               01_问题 02_设计 03_实验 04_面试拷问
data/demo/          demo 用的 1,600 条突变
reports/            map_all.json, describe_all.json
```

## 数据与许可

ProteinGym（OATML-Markslab），学术使用；本项目只读取其公开的 substitution CSV。
ESM-2 权重来自 facebook/esm2_t33_650M_UR50D（MIT）。