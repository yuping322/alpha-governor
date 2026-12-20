# Alpha Governor 严格 PIT 滚动回测审计报告

- **回测区间**：`2024-07-17` 至 `2025-08-11`（共 `279` 个交易日）
- **对比模式**：`benchmark_0`, `dynamic_raw`, `dynamic_governed`
- **§6.4 否决检验结论**：**PASS**（dynamic_governed 扣费后净年化收益超越 benchmark_0 +1.94%（夏普差 +0.12），年化单边换手变化 -11.28x，通过 §6.4 否决检验。）

## 1. 三模式核心绩效对比（同样本严格 PIT）

| 模式 | 毛年化收益 | 净年化收益 | 年化波动率 | 净夏普 | 最大回撤 | 卡玛比率 | 年化单边换手 | 年化成本拖累 | 累计成本拖累 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Benchmark-0（固定等权基线 / 无缓冲 / 单批次） | 28.77% | 22.58% | 19.02% | 1.17 | -14.05% | 1.61 | 15.93x | 6.19% | 7.03% |
| Dynamic-Raw（动态调权 / 无缓冲 / 单批次） | 24.75% | 20.73% | 19.20% | 1.08 | -15.04% | 1.38 | 10.58x | 4.02% | 4.55% |
| Dynamic-Governed（动态调权 / 非对称缓冲 / 3批次 / SF01叠加） | 26.32% | 24.52% | 18.46% | 1.28 | -13.96% | 1.76 | 4.65x | 1.80% | 2.04% |

## 2. 因子组间相关性与冗余度诊断

- **评估因子组数**：`15`（有效组对总数：`105`）
- **组间绝对相关性均值 / 中位数**：`0.116` / `0.096`
- **最大绝对相关性**：`0.409`（相关系数区间：`[-0.387, 0.409]`）
- **高冗余因子对数量**：`5`（占比：`4.76%`）

| 因子组 A | 因子组 B | 平均截面秩相关系数 |
| :--- | :--- | :---: |
| `SF13` | `SF14` | 0.409 |
| `SF06` | `SF07` | -0.387 |
| `SF01` | `SF02` | 0.384 |
| `SF04` | `SF10` | 0.377 |
| `SF09` | `SF10` | -0.357 |

## 3. 因子生命周期状态变迁摘要

- **`benchmark_0`**：共发生 `0` 次状态迁移（无状态切换）
- **`dynamic_raw`**：共发生 `33` 次状态迁移，主要路径：`ACTIVE -> COOLDOWN` (15次)、`COOLDOWN -> RETIRED` (12次)、`COOLDOWN -> ACTIVE` (3次)、`SHADOW -> CANDIDATE` (1次)、`CANDIDATE -> SHADOW` (1次)
- **`dynamic_governed`**：共发生 `33` 次状态迁移，主要路径：`ACTIVE -> COOLDOWN` (15次)、`COOLDOWN -> RETIRED` (12次)、`COOLDOWN -> ACTIVE` (3次)、`SHADOW -> CANDIDATE` (1次)、`CANDIDATE -> SHADOW` (1次)

### `dynamic_governed` 最近状态迁移记录（最多 10 条）

| 日期 | 因子组 | 原状态 | 新状态 | OOS ICIR | 触发原因 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `2024-12-31 00:00:00` | `SF04` | `COOLDOWN` | `RETIRED` | -1.121 | `cooldown_limit_exceeded` |
| `2025-01-07 00:00:00` | `SF10` | `COOLDOWN` | `RETIRED` | -1.384 | `cooldown_limit_exceeded` |
| `2025-01-14 00:00:00` | `SF02` | `COOLDOWN` | `RETIRED` | -0.539 | `cooldown_limit_exceeded` |
| `2025-01-14 00:00:00` | `SF15` | `CANDIDATE` | `SHADOW` | 0.116 | `candidate_promoted_to_shadow` |
| `2025-01-21 00:00:00` | `SF01` | `COOLDOWN` | `RETIRED` | -0.383 | `cooldown_limit_exceeded` |
| `2025-02-11 00:00:00` | `SF15` | `SHADOW` | `ACTIVE` | 0.342 | `shadow_promoted_to_active` |
| `2025-02-25 00:00:00` | `SF12` | `ACTIVE` | `COOLDOWN` | -0.185 | `icir_below_demote_threshold` |
| `2025-04-01 00:00:00` | `SF12` | `COOLDOWN` | `ACTIVE` | 0.157 | `icir_recovered_from_cooldown` |
| `2025-04-15 00:00:00` | `SF15` | `ACTIVE` | `COOLDOWN` | -0.232 | `icir_below_demote_threshold` |
| `2025-06-10 00:00:00` | `SF15` | `COOLDOWN` | `RETIRED` | -0.513 | `cooldown_limit_exceeded` |

## 4. §6.4 否决检验结论（Negation Verdict）

- **最终判定**：**通过（PASS）**
- **净年化超额收益（`dynamic_governed` vs `benchmark_0`）**：`1.94%`（达标：`是`）
- **净夏普比率提升**：`0.12`（达标：`是`）
- **最大回撤改善**：`0.10%`（正值表示回撤收窄）
- **年化单边换手降幅**：`11.28x`（年化节省交易成本：`439.0 bps`）
- **诊断说明**：dynamic_governed 扣费后净年化收益超越 benchmark_0 +1.94%（夏普差 +0.12），年化单边换手变化 -11.28x，通过 §6.4 否决检验。
