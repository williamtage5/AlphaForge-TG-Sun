import argparse
import os
from datetime import datetime
from typing import Dict, List

import pandas as pd
import yaml

from src import stage1_mine, stage2_combine, stage3_eval


def _date_shift_days(d: str, days: int) -> str:
    return (pd.Timestamp(d) + pd.Timedelta(days=days)).strftime("%Y-%m-%d")


def _year_end(date_str: str) -> int:
    return int(date_str[:4])


def _load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _ensure_list(x):
    if isinstance(x, list):
        return x
    return [x]


def _single_fold_from_cfg(cfg: Dict) -> Dict:
    data = cfg["data"]
    split = cfg["single_split"]
    return {
        "fold_name": "single",
        "train_start": split["train_start"],
        "train_end": split["train_end"],
        "valid_start": split["valid_start"],
        "valid_end": split["valid_end"],
        "test_start": split["test_start"],
        "test_end": split["test_end"],
        "split_train_end_year": _year_end(split["train_end"]),
        "stage1_train_end_year": _year_end(split["train_end"]),
        "instruments": data["instruments"],
        "freq": data["freq"],
    }


def _walk_forward_folds(cfg: Dict) -> List[Dict]:
    data = cfg["data"]
    wf = cfg["walk_forward"]
    stride_days = int(wf["stride_days"])
    train_days = int(wf["train_days"])
    valid_days = int(wf["valid_days"])
    test_days = int(wf["test_days"])
    global_start = pd.Timestamp(wf["global_start"])
    global_end = pd.Timestamp(wf["global_end"])

    folds = []
    k = 0
    cursor = global_start
    while True:
        train_start = cursor
        train_end = train_start + pd.Timedelta(days=train_days - 1)
        valid_start = train_end + pd.Timedelta(days=1)
        valid_end = valid_start + pd.Timedelta(days=valid_days - 1)
        test_start = valid_end + pd.Timedelta(days=1)
        test_end = test_start + pd.Timedelta(days=test_days - 1)
        if test_end > global_end:
            break
        folds.append(
            {
                "fold_name": f"fold_{k:03d}",
                "train_start": train_start.strftime("%Y-%m-%d"),
                "train_end": train_end.strftime("%Y-%m-%d"),
                "valid_start": valid_start.strftime("%Y-%m-%d"),
                "valid_end": valid_end.strftime("%Y-%m-%d"),
                "test_start": test_start.strftime("%Y-%m-%d"),
                "test_end": test_end.strftime("%Y-%m-%d"),
                "split_train_end_year": train_end.year,
                "stage1_train_end_year": train_end.year,
                "instruments": data["instruments"],
                "freq": data["freq"],
            }
        )
        cursor = cursor + pd.Timedelta(days=stride_days)
        k += 1
    return folds


def _run_fold(cfg: Dict, fold: Dict, stage: str):
    paths = cfg["paths"]
    stage1 = cfg["stage1"]
    stage2 = cfg["stage2"]
    seeds = _ensure_list(cfg["seeds"])

    exp_root = os.path.join(paths["output_dir"], cfg["exp_name"], fold["fold_name"])
    os.makedirs(exp_root, exist_ok=True)

    if stage in ("stage1", "all"):
        stage1_mine.main(
            instruments=fold["instruments"],
            freq=fold["freq"],
            seeds=str(seeds),
            cuda=cfg["cuda"],
            save_name=f"{cfg['exp_name']}_{fold['fold_name']}",
            output_dir=exp_root,
            qlib_data_path=paths["qlib_data_path"],
            cache_dir=paths["cache_dir"],
            train_start=fold["train_start"],
            train_end=fold["train_end"],
            valid_start=fold["valid_start"],
            valid_end=fold["valid_end"],
            test_start=fold["test_start"],
            test_end=fold["test_end"],
            split_train_end_year=fold["split_train_end_year"],
            zoo_size=stage1["zoo_size"],
            corr_thresh=stage1["corr_thresh"],
            ic_thresh=stage1["ic_thresh"],
            icir_thresh=stage1["icir_thresh"],
            max_outer_loops=stage1.get("max_outer_loops", -1),
            smoke=bool(cfg.get("smoke", False)),
        )

    if stage in ("stage2", "all"):
        stage2_combine.main(
            instruments=fold["instruments"],
            stage1_train_end_year=fold["stage1_train_end_year"],
            split_train_end_year=fold["split_train_end_year"],
            freq=fold["freq"],
            seeds=str(seeds),
            cuda=cfg["cuda"],
            save_name=f"{cfg['exp_name']}_{fold['fold_name']}",
            output_dir=exp_root,
            qlib_data_path=paths["qlib_data_path"],
            cache_dir=paths["cache_dir"],
            train_start=fold["train_start"],
            train_end=fold["train_end"],
            valid_start=fold["valid_start"],
            valid_end=fold["valid_end"],
            test_start=fold["test_start"],
            test_end=fold["test_end"],
            n_factors=stage2["n_factors"],
            window=stage2["window"],
        )

    if stage in ("stage3", "all"):
        stage3_eval.main(
            exp_name=cfg["exp_name"],
            save_name=f"{cfg['exp_name']}_{fold['fold_name']}",
            output_dir=paths["output_dir"],
            instruments=fold["instruments"],
            stage1_train_end_year=fold["stage1_train_end_year"],
            split_train_end_year=fold["split_train_end_year"],
            seeds=seeds,
            n_factors=stage2["n_factors"],
            window=stage2["window"],
            freq=fold["freq"],
            qlib_data_path=paths["qlib_data_path"],
            cache_dir=paths["cache_dir"],
            train_start=fold["train_start"],
            train_end=fold["train_end"],
            valid_start=fold["valid_start"],
            valid_end=fold["valid_end"],
            test_start=fold["test_start"],
            test_end=fold["test_end"],
            fold_name=fold["fold_name"],
        )


def _merge_outputs(cfg: Dict, folds: List[Dict]):
    base = os.path.join(cfg["paths"]["output_dir"], cfg["exp_name"])
    stage2 = cfg["stage2"]
    seeds = _ensure_list(cfg["seeds"])
    all_factor_values = []
    all_ensemble_values = []
    all_formulas = []
    all_metrics = []
    fold_meta = {f["fold_name"]: f for f in folds}
    for fold in folds:
        fold_name = fold["fold_name"]
        sub_base = os.path.join(base, fold_name)
        for seed in seeds:
            seed_dir = os.path.join(
                sub_base, f"{cfg['exp_name']}_{fold_name}_{fold['instruments']}_{fold['stage1_train_end_year']}_{seed}"
            )
            name = f"{fold['split_train_end_year']}_{stage2['n_factors']}_{stage2['window']}_{seed}"
            fv = os.path.join(seed_dir, f"daily_factor_values_{name}.pkl")
            ev = os.path.join(seed_dir, f"daily_ensemble_values_{name}.pkl")
            fs = os.path.join(seed_dir, f"daily_factor_selection_{name}.csv")
            if os.path.exists(fv):
                df = pd.read_pickle(fv)
                df["fold"] = fold_name
                df["seed"] = seed
                all_factor_values.append(df)
            if os.path.exists(ev):
                df = pd.read_pickle(ev)
                df["fold"] = fold_name
                df["seed"] = seed
                all_ensemble_values.append(df)
            if os.path.exists(fs):
                df = pd.read_csv(fs)
                df["fold"] = fold_name
                df["seed"] = seed
                all_formulas.append(df)

        metric_path = os.path.join(base, fold_name, "metrics_stage3.csv")
        if os.path.exists(metric_path):
            dfm = pd.read_csv(metric_path)
            if dfm.empty:
                continue

            # Keep one metric row per fold:
            # prefer seed=="mean" if present; otherwise average across seeds.
            if "seed" in dfm.columns and (dfm["seed"].astype(str) == "mean").any():
                fold_df = dfm[dfm["seed"].astype(str) == "mean"].copy()
            else:
                num_cols = [c for c in ["ic", "ric", "icir", "ricir"] if c in dfm.columns]
                if not num_cols:
                    continue
                grouped = dfm.groupby("scope", as_index=False)[num_cols].mean()
                fold_df = grouped.copy()
                fold_df["seed"] = "mean"

            meta = fold_meta[fold_name]
            fold_df["fold"] = fold_name
            fold_df["train_start"] = meta["train_start"]
            fold_df["train_end"] = meta["train_end"]
            fold_df["valid_start"] = meta["valid_start"]
            fold_df["valid_end"] = meta["valid_end"]
            fold_df["test_start"] = meta["test_start"]
            fold_df["test_end"] = meta["test_end"]
            all_metrics.append(fold_df)

    if all_factor_values:
        pd.concat(all_factor_values, axis=0, ignore_index=True).to_pickle(
            os.path.join(base, "merged_daily_factor_values.pkl")
        )
    if all_ensemble_values:
        pd.concat(all_ensemble_values, axis=0, ignore_index=True).to_pickle(
            os.path.join(base, "merged_daily_ensemble_values.pkl")
        )
    if all_formulas:
        pd.concat(all_formulas, axis=0, ignore_index=True).to_csv(
            os.path.join(base, "merged_daily_formula_selection.csv"), index=False
        )
    if all_metrics:
        merged = pd.concat(all_metrics, axis=0, ignore_index=True)
        num_cols = [c for c in ["ic", "ric", "icir", "ricir"] if c in merged.columns]
        if num_cols:
            overall = merged.groupby("scope", as_index=False)[num_cols].mean()
            overall["seed"] = "mean_over_folds"
            overall["fold"] = "all_folds_mean"
            overall["train_start"] = ""
            overall["train_end"] = ""
            overall["valid_start"] = ""
            overall["valid_end"] = ""
            overall["test_start"] = ""
            overall["test_end"] = ""
            merged = pd.concat([merged, overall], axis=0, ignore_index=True)
        front_cols = [
            "fold",
            "train_start",
            "train_end",
            "valid_start",
            "valid_end",
            "test_start",
            "test_end",
        ]
        ordered = front_cols + [c for c in merged.columns if c not in front_cols]
        merged = merged[ordered]
        merged.to_csv(os.path.join(base, "merged_metrics.csv"), index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to config yaml")
    parser.add_argument("--stage", default="all", choices=["stage1", "stage2", "stage3", "all"])
    args = parser.parse_args()

    cfg = _load_config(args.config)
    mode = cfg.get("mode", "single_split")
    if mode == "single_split":
        folds = [_single_fold_from_cfg(cfg)]
    elif mode == "walk_forward":
        folds = _walk_forward_folds(cfg)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    for fold in folds:
        _run_fold(cfg, fold, args.stage)
    if args.stage in ("all", "stage3"):
        _merge_outputs(cfg, folds)


if __name__ == "__main__":
    main()
