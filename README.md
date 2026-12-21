# Alpha-Governor v8.1 (Unified Main Package)

Alpha-Governor v8.1 统一收口了 `v1.0-mvp` 的模块化骨架与 `v4–v8` 验证有效的慢速治理核心，彻底剔除了 `v7` 中带随机种子的 PCA + K-Means 路径（`seed=42`），并保持与 SAA（`short-alpha-admission`）的**零外部依赖边界**。

## 核心架构（4 层方案落地）

1. **因子层与去重聚类（`factors/` + `evaluation/clustering.py`）**
   - 取消 `v4/v5` 硬编码数字索引 `DEFAULT_FACTOR_FAMILIES`（`0..29`），统一使用基于 `FactorRegistry` 元数据的字符串因子 ID 映射（`resolve_family_map`）。
   - `clustering.py` 新增 `compute_correlation_penalty`（冗余相关性惩罚加权，已直接接入 `AsymmetricGovernorV8`）与 `gram_schmidt_orthogonalize`（严格截面、零未来函数的修正 Gram-Schmidt 正交化）。

2. **自动化 5 项硬准入与生命周期门控（`evaluation/admission.py` + `evaluation/lifecycle.py`）**
   - `admission.py` 提供 `evaluate_factor_admission` / `run_admission_batch`：检查 IC/ICIR、信号半衰期（换手约束）、与活跃库最大相关性、增量夏普、H1/H2 一致性及零随机种子确定性安慰剂检验。
   - `LifecycleManager`（5 态 `CANDIDATE / SHADOW / ACTIVE / COOLDOWN / RETIRED`）已前置接入 `AsymmetricGovernorV8`，支持连续失效自动降权至 `COOLDOWN` 以及 `data_health_ok=False` 秒级隔离。

3. **零随机种子慢速治理器（`allocator/v8_governor.py`）**
   - 保留 `expanding_blend=0.75`、`rolling_window_days=252`、`shrinkage_k=12.0`、`ema_alpha=0.25`、`factor_cap=0.15`、`family_cap=0.30` 与严格因果窗口 `s <= t - (H + 1)`。
   - 提供确定性 `build_static9_invvol_ir_weights`（`InvVol × IR`）及 `apply_futures_hedge_overlay` / `apply_bond_etf_overlay`。

4. **快慢分轨执行（`portfolio/execution_overlay.py` + `build_buffered_weights_v8`）**
   - `ExecutionOverlay1d` 已重新接在慢速缓冲优化器前端：短周期量价因子**只否决/微调新买候选，绝不触发老持仓卖出**。
   - 慢轨保留 `hold_buffer=80`、`industry_cap=0.20`、`max_monthly_turnover=0.25`、`sqrt_cap` 加权及涨跌停/流动性保护。

## 与 `factor-evaluation` 的职责边界

- `alpha-governor` 现直接依赖 `factor-evaluation>=1.0.0`，将无状态截面统计、相关性矩阵、零膨胀检测与双零 RNG 移位安慰剂统一委托给 `factor-evaluation`。
- 组合权重分配逻辑（`shrunk_ir_weights`、`cluster_capped_weights`、`compute_correlation_penalty`、`apply_crowding_discount`）集中收口在 `alpha_governor.allocator.weights`。
- `evaluation/lifecycle.py` 中的 `LifecycleManager` 保留为 5 态实盘运维状态机（滞回驻留 + 数据健康紧急隔离），与 `factor_evaluation.evaluate_factor_lifecycle`（无状态历史诊断）分工明确。

## 四层量化架构桥接（`factor_manifest/1.0` -> `strategy-evaluation` -> SAA）

`alpha_governor.reporting.manifest_bridge` 提供 `verdicts_to_batch_admission`、`mining_report_to_batch_admission` 与 `export_v10_factor_manifest`，将 v10 准入裁决或挖掘报告统一委托给 `factor_evaluation.export_admitted_factors_manifest` 导出为标准 `factor_manifest/1.0`（`LONG_ALPHA` / `DUAL_TRACK` / `RIGHT_TAIL_PIT_ALPHA` -> `MAIN_POOL`；`AVOIDANCE_GATE` / `BINARY_EVENT_GATE` -> `GATE_ONLY`；粗筛 `MiningReport` 强制 fail-closed 输出 `gate6_pass=False`）。

端到端 4 步串联命令：

```bash
# 1. SAA 导出实盘参考基准包（目录形式：bundle_meta.json + live_engine_returns.parquet + pit_factors_5f.parquet）
python -c "from short_alpha_admission.reporting.reference_bundle_export import export_live_reference_bundle; ..."

# 2. Alpha-Governor 挖掘/v10 准入并导出标准 factor_manifest/1.0
python scripts/run_factor_mining_factory.py --demo --run-v10-admission --export-manifest artifacts/admitted_factors_manifest.json

# 3. strategy-evaluation 执行 Gate 1-5 准入并签发 <strategy_id>_passport.json
strategy-eval check \
  --card strategy_card.yaml \
  --entrypoint my_pkg.strategy:build_weights \
  --qdata-root /path/to/Shared_Quant_Market_Data_FullA \
  --factor-manifest artifacts/admitted_factors_manifest.json \
  --bundle-dir artifacts/live_reference_bundle \
  --output-dir artifacts/strategy_eval

# 4. strategy-evaluation 校验权重哈希 + SAA 执行实盘准入护照核验
strategy-eval verify-passport --passport artifacts/strategy_eval/<strategy_id>_passport.json --kind strategy
saa admission --profile <profile_id> --passport artifacts/strategy_eval/<strategy_id>_passport.json --verify-passport-only
```

## 快速运行测试

```bash
pytest
```
