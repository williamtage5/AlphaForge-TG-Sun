from alphagen_generic.features import open_
from gan.utils import Builders
from alphagen_generic.features import *
from alphagen.data.expression import *

import os


def _build_qlib_path(freq, qlib_path=None):
    if qlib_path is not None:
        return qlib_path
    env_path = os.environ.get("AFF_QLIB_DATA_PATH")
    if env_path:
        return {"day": env_path}
    return {"day": "~/.qlib/qlib_data/cn_data_rolling"}


def _cache_root(cache_dir=None):
    if cache_dir is not None:
        return cache_dir
    return os.environ.get("AFF_CACHE_DIR", "pkl")


def get_data_by_split(
    train_start,
    train_end,
    valid_start,
    valid_end,
    test_start,
    test_end,
    instruments=None,
    target=None,
    freq=None,
    qlib_path=None,
    cache_dir=None,
):
    qlib_path = _build_qlib_path(freq, qlib_path=qlib_path)
    cache_dir = _cache_root(cache_dir)

    from gan.utils import load_pickle, save_pickle
    get_data_my = StockData

    valid_head_start = f"{int(valid_start[:4]) - 2}-01-01"
    test_head_start = f"{int(test_start[:4]) - 2}-01-01"

    name = instruments + "_pkl_" + str(target).replace("/", "_").replace(" ", "") + "_" + freq
    name = (
        f"{name}_{train_start}_{train_end}_{valid_start}_{valid_end}_{test_start}_{test_end}"
    )
    root = os.path.join(cache_dir, name)
    try:
        data = load_pickle(os.path.join(root, "data.pkl"))
        data_valid = load_pickle(os.path.join(root, "data_valid.pkl"))
        data_valid_withhead = load_pickle(os.path.join(root, "data_valid_withhead.pkl"))
        data_test = load_pickle(os.path.join(root, "data_test.pkl"))
        data_test_withhead = load_pickle(os.path.join(root, "data_test_withhead.pkl"))
    except Exception:
        print("Data not exist, load from qlib")
        data = get_data_my(instruments, train_start, train_end, raw=True, qlib_path=qlib_path, freq=freq)
        data_valid = get_data_my(instruments, valid_start, valid_end, raw=True, qlib_path=qlib_path, freq=freq)
        data_valid_withhead = get_data_my(
            instruments, valid_head_start, valid_end, raw=True, qlib_path=qlib_path, freq=freq
        )
        data_test = get_data_my(instruments, test_start, test_end, raw=True, qlib_path=qlib_path, freq=freq)
        data_test_withhead = get_data_my(
            instruments, test_head_start, test_end, raw=True, qlib_path=qlib_path, freq=freq
        )

        os.makedirs(root, exist_ok=True)
        save_pickle(data, os.path.join(root, "data.pkl"))
        save_pickle(data_valid, os.path.join(root, "data_valid.pkl"))
        save_pickle(data_valid_withhead, os.path.join(root, "data_valid_withhead.pkl"))
        save_pickle(data_test, os.path.join(root, "data_test.pkl"))
        save_pickle(data_test_withhead, os.path.join(root, "data_test_withhead.pkl"))

    try:
        data_all = load_pickle(os.path.join(root, "data_all.pkl"))
    except Exception:
        data_all = get_data_my(instruments, train_start, test_end, raw=True, qlib_path=qlib_path, freq=freq)
        save_pickle(data_all, os.path.join(root, "data_all.pkl"))
    return data_all, data, data_valid, data_valid_withhead, data_test, data_test_withhead, name


def get_data_by_year(
    train_start = 2010,train_end=2019,valid_year=2020,test_year =2021,
    instruments=None, target=None,freq=None, qlib_path=None, cache_dir=None,
):
    train_dates=(f"{train_start}-01-01", f"{train_end}-12-31")
    val_dates=(f"{valid_year}-01-01", f"{valid_year}-12-31")
    test_dates=(f"{test_year}-01-01", f"{test_year}-12-31")

    train_start, train_end = train_dates
    valid_start, valid_end = val_dates
    test_start, test_end = test_dates
    return get_data_by_split(
        train_start=train_start,
        train_end=train_end,
        valid_start=valid_start,
        valid_end=valid_end,
        test_start=test_start,
        test_end=test_end,
        instruments=instruments,
        target=target,
        freq=freq,
        qlib_path=qlib_path,
        cache_dir=cache_dir,
    )
