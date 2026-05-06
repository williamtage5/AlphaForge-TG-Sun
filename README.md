# AlphaForge AFF 因子生成器

本项目是从原 AlphaForge 中抽取出的 AFF-only 版本，只保留以下三段流程：

1. Stage1：挖掘 alpha 因子表达式（候选因子库）
2. Stage2：按日期动态筛选并线性组合因子
3. Stage3：在测试段计算 IC/RIC/ICIR/RICIR 并做折间汇总

---

## 1. 环境与快速运行

```bash
source /root/AlphaForge/.venv/bin/activate
cd /root/AlphaForge/AlphaForge_for_Target_Feature_and_TimeRange
PYTHONPATH=. python src/run_aff.py --config config.yaml --stage all
```

也可分阶段执行：

```bash
PYTHONPATH=. python src/run_aff.py --config config.yaml --stage stage1
PYTHONPATH=. python src/run_aff.py --config config.yaml --stage stage2
PYTHONPATH=. python src/run_aff.py --config config.yaml --stage stage3
```

---

## 2. 输入数据格式（重点）

本项目输入是 **Qlib CN 日频数据目录**，在 `config.yaml` 中通过 `paths.qlib_data_path` 指定。  
当前默认路径：

- `/root/autodl-tmp/qlib/qlib_data/cn_data_rolling`

### 2.1 字段要求

本项目读取的是 Qlib provider 数据，不是自定义 CSV。  
至少需要可用的原始字段：

- `open`
- `close`
- `high`
- `low`
- `volume`

当前目标定义在 [features.py](/root/AlphaForge/AlphaForge_for_Target_Feature_and_TimeRange/alphagen_generic/features.py)：

- `target = Ref(close,-21)/Ref(close,-1)-1`

含义：约 20 个交易日未来收益率（用 `close` 构造）。

### 2.2 在代码中的读取与整理

数据入口是 [data.py](/root/AlphaForge/AlphaForge_for_Target_Feature_and_TimeRange/gan/utils/data.py) 的 `get_data_by_split(...)`。  
内部调用 [stock_data.py](/root/AlphaForge/AlphaForge_for_Target_Feature_and_TimeRange/alphagen_qlib/stock_data.py) 的 `StockData`：

1. 通过 QlibDataLoader 拉取表达式字段；
2. 得到 `(datetime, instrument)` 的 MultiIndex DataFrame；
3. 重建完整日期-股票网格；
4. 缺失值做 `ffill -> bfill -> fillna(0.0)`；
5. 转为张量供 Stage1/2/3 使用。

### 2.3 内部张量形状

在 `StockData._get_data()` 中，特征张量组织为：

- `data.shape = (n_days_total, n_features, n_stocks)`

默认 `n_features=5`（open/close/high/low/volume）。

注意：

- 类中默认有 `max_backtrack_days=100`、`max_future_days=30`；
- 实际可用交易日为 `n_days = total_days - backtrack - future`。

### 2.4 缓存机制

每个切分会缓存到 `paths.cache_dir`（默认 `.../cache`），命名包含：

- 标的池
- 目标表达式
- 频率
- train/valid/test 日期区间

避免重复读取 Qlib，重复实验会更快。

---

## 3. 时间区间与滚动切分（walk-forward）

当前默认模式：

- `mode: walk_forward`

对应配置（`config.yaml`）：

- `global_start: 2008-01-01`
- `global_end: 2020-09-25`
- `train_days: 3000`
- `valid_days: 252`
- `test_days: 126`
- `stride_days: 126`

### 3.1 生成每折的方法

对每一折 `k`：

1. 先取连续 `3000` 天作为训练段；
2. 紧接着取 `252` 天作为验证段；
3. 再取 `126` 天作为测试段；
4. 下一折整体向前移动 `126` 天；
5. 若测试段结束日超过 `global_end`，停止生成新折。

这就是“固定窗口长度 + 固定步长”的时间滚动研究框架。

---

## 4. 当前默认参数（已固定）

当前已固定为本仓库验证通过且有提升的一组参数：

- `mode: walk_forward`
- `seeds: [0]`
- `data.instruments: csi300`
- `walk_forward.global_start: 2008-01-01`
- `walk_forward.global_end: 2020-09-25`
- `walk_forward.train_days: 3000`
- `walk_forward.valid_days: 252`
- `walk_forward.test_days: 126`
- `walk_forward.stride_days: 126`
- `stage1.zoo_size: 100`
- `stage1.corr_thresh: 0.7`
- `stage1.ic_thresh: 0.03`
- `stage1.icir_thresh: 0.1`
- `stage1.max_outer_loops: -1`
- `stage2.n_factors: 10`
- `stage2.window: inf`

---

## 5. 三阶段输入输出契约

### 5.1 Stage1（挖掘因子）

输入：

- 当前折训练段数据
- 目标表达式 `Ref(close,-21)/Ref(close,-1)-1`
- Stage1 超参数（`zoo_size`、阈值等）

输出（每折每 seed）：

- `z_bld_zoo_final.pkl`
- `csv_zoo_final.csv`

含义：最终候选因子库（表达式 + 分数等）。

### 5.2 Stage2（动态组合）

输入：

- Stage1 因子库
- 当前折 train+valid+test 数据
- `n_factors`、`window`

过程（按日执行）：

1. 计算候选因子历史表现；
2. 每个交易日基于历史窗口筛选因子（最多 `n_factors`）；
3. 用线性回归求当日权重并融合成最终信号。

输出（每折每 seed）：

- `daily_factor_selection_*.csv`
- `daily_factor_values_*.pkl`
- `daily_ensemble_values_*.pkl`
- `pred_*.pt` / `pred_valid_*.pt`

### 5.3 Stage3（评估）

输入：

- Stage2 的 `pred_*.pt`
- 同期测试段目标值

输出：

- 每折 `metrics_stage3.csv`
- 总目录 `merged_metrics.csv`（每折一行 + `all_folds_mean` 一行）

---

## 6. 输出文件格式说明

输出根目录：

- `out/{exp_name}/`

每折目录：

- `out/{exp_name}/fold_000/...`
- `out/{exp_name}/fold_001/...`
- ...

### 6.1 关键文件字段

1) `daily_factor_selection_*.csv`（示例列）

- `date`
- `rank`
- `expr_idx`
- `expr`
- `weight`
- `intercept`
- `n_selected`

2) `daily_factor_values_*.pkl`（DataFrame）

- 结构示例：`(1395190, 7)`
- 列示例：`date, instrument, rank, expr_idx, expr, weight, factor_value`

3) `daily_ensemble_values_*.pkl`（DataFrame）

- 列：`date, instrument, ensemble_value`

4) `merged_metrics.csv`

- 前置列：`fold, train_start, train_end, valid_start, valid_end, test_start, test_end`
- 指标列：`ic, ric, icir, ricir`
- 标识列：`seed, scope`
- 最后一行：`fold=all_folds_mean`（跨折均值）

---

## 7. 当前版本实测指标（本仓库最新一次重跑）

实验名：

- `exp_name = aff_only_multifold_longrange`

指标文件：

- `out/aff_only_multifold_longrange/merged_metrics.csv`

`all_folds_mean`：

- `IC = 0.06784097414294427`
- `RIC = 0.0005408121188255899`
- `ICIR = 0.24823475019498306`
- `RICIR = -0.006060281937772577`

折数：

- 11 折（`fold_000` ~ `fold_010`）。
