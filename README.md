# Alpha-Governor v10.1 (Slim Factor Generation & Portfolio Governance Package)

Alpha-Governor 聚焦于**因子生成/候选库**、**零随机种子多周期组合治理（v8/v9/v10.1）**与**快慢分轨执行**，彻底移除仓内重复的离线因子准入评估引擎，所有离线因子体检与白名单签发统一收口到 [`factor-evaluation`](https://github.com/yuping322/factor-evaluation)。

## 职责边界（瘦身后）

1. **因子生成与股票池构建（`factors/` + `mining/candidate_bank.py` + `mining/pool_matrix.py`）**
   - 负责从 Full-A 数据湖或合成数据生成候选因子面板与可交易股票池掩码。
2. **统一因子评估入口（`mining/fe_pipeline.py` -> `factor-evaluation`）**
   - `evaluate_candidates_with_factor_evaluation` 直接将候选因子面板、股票池掩码和核心对照库送入 `factor_evaluation.audit_factor_batch` 执行原生 6-Gate 体检，并直接委托 `factor_evaluation.export_admitted_factors_manifest` 导出标准 `factor_manifest/1.0`。
   - 仓内不再维护自建因子准入漏斗（已移除旧 `evaluation/admission.py`、`evaluation/v10_admission.py`、`mining/factory.py`）。
3. **组合治理、去重聚类与实盘运维状态机（`allocator/` + `clustering/` + `evaluation/lifecycle.py` + `evaluation/crowding.py`）**
   - 保留零随机种子慢速/双轨治理器（`AsymmetricGovernorV8`、`ClusterGovernorV9`、`AlphaGovernorV10`）、Ward 聚类残差化、拥挤度折扣与 5 态实盘运维状态机 `LifecycleManager`。
4. **快慢分轨执行与组合审计（`portfolio/` + `reporting/`）**
   - 保留 `ExecutionOverlay1d`、`DualHorizonStaggeredExecutor`、`build_static_hybrid_executor` 与组合级 Beta 审计 `audit_portfolio_beta_exposure`。

## 端到端运行（因子生成 -> `factor-evaluation` 6-Gate 评估 -> 导出清单）

```bash
# 合成零随机种子冒烟（生成候选因子 -> factor-evaluation 6-Gate 评估 -> 导出 factor_manifest/1.0）
python3 scripts/run_factor_mining_factory.py --demo --pools ZZ800 --manifest-pool ZZ800 --out-dir reports/fe_audit_demo

# Full-A 实盘数据湖批量生成与评估
python3 scripts/run_factor_mining_factory.py \
  --data-dir /path/to/Shared_Quant_Market_Data_FullA/market_data \
  --start-date 2018-01-01 --end-date 2026-12-18 \
  --pools ZZ800,FullA_Liquid \
  --out-dir reports/fe_audit_fulla
```

## 快速运行测试

```bash
pytest
```
