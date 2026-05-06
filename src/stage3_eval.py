import os
from typing import Dict, List

import pandas as pd
import torch

from alphagen.utils.correlation import batch_pearsonr, batch_spearmanr
from alphagen_generic.features import target
from gan.utils.data import get_data_by_split


def _calc_metrics(pred: torch.Tensor, tgt: torch.Tensor) -> Dict[str, float]:
    ic = torch.nan_to_num(batch_pearsonr(pred, tgt), nan=0.0)
    ric = torch.nan_to_num(batch_spearmanr(pred, tgt), nan=0.0)
    return {
        "ic": float(ic.mean().item()),
        "ric": float(ric.mean().item()),
        "icir": float((ic.mean() / ic.std()).item()),
        "ricir": float((ric.mean() / ric.std()).item()),
    }


def main(
    exp_name: str,
    save_name: str,
    output_dir: str,
    instruments: str,
    stage1_train_end_year: int,
    split_train_end_year: int,
    seeds: List[int],
    n_factors: int,
    window,
    freq: str,
    qlib_data_path: str,
    cache_dir: str,
    train_start: str,
    train_end: str,
    valid_start: str,
    valid_end: str,
    test_start: str,
    test_end: str,
    fold_name: str = "single",
) -> str:
    os.environ["AFF_QLIB_DATA_PATH"] = qlib_data_path
    os.environ["AFF_CACHE_DIR"] = cache_dir

    data_all, _, _, _, data_test, _, _ = get_data_by_split(
        train_start=train_start,
        train_end=train_end,
        valid_start=valid_start,
        valid_end=valid_end,
        test_start=test_start,
        test_end=test_end,
        instruments=instruments,
        target=target,
        freq=freq,
        qlib_path={"day": qlib_data_path},
        cache_dir=cache_dir,
    )
    tgt = target.evaluate(data_all)[-data_test.n_days :]

    rows = []
    preds = []
    name = f"{split_train_end_year}_{n_factors}_{window}_{{seed}}"
    for seed in seeds:
        seed_dir = os.path.join(
            output_dir,
            exp_name,
            fold_name,
            f"{save_name}_{instruments}_{stage1_train_end_year}_{seed}",
        )
        pred_path = os.path.join(seed_dir, f"pred_{name.format(seed=seed)}.pt")
        if not os.path.exists(pred_path):
            continue
        pred = torch.load(pred_path, map_location="cpu")
        m = _calc_metrics(pred, tgt.cpu())
        m.update({"seed": seed, "scope": "all_tail"})
        rows.append(m)
        preds.append(pred)

    if preds:
        ens = torch.stack(preds, dim=0).mean(dim=0)
        em = _calc_metrics(ens, tgt.cpu())
        em.update({"seed": "mean", "scope": "all_tail"})
        rows.append(em)

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(output_dir, exp_name, fold_name, "metrics_stage3.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out_df.to_csv(out_path, index=False)
    return out_path


if __name__ == "__main__":
    import fire

    fire.Fire(main)
