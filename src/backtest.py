"""Khung đánh giá: gốc dự báo, chia tập theo thời gian, cross-validation, bảng dự báo chuẩn.

Giao thức dự báo (day-ahead):

- Gốc dự báo ``t0`` là 23:00 UTC mỗi ngày. Tại ``t0`` mô hình dự báo 24 giờ
  ``t0 .. t0+23h`` (bước dự báo ``h = 1..24``).
- Thông tin được dùng: phụ tải thực đo đến hết giờ ``t0-1h``, lịch và thời tiết của 24 giờ đích.
- Mọi mô hình trả kết quả về cùng một dạng bảng (``forecast_frame``) nên được chấm
  điểm bằng cùng một hàm.
"""

import numpy as np
import pandas as pd

from src.config import CFG, Config

# %% Gốc dự báo và chia tập

MODEL_LABELS = {
    "naive_24h": "Naive: cùng giờ hôm qua",
    "naive_168h": "Naive: cùng giờ tuần trước",
    "holt_winters": "Holt-Winters",
    "tso": "Dự báo của đơn vị vận hành (tham chiếu)",
    "ridge": "Ridge",
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "lgbm": "LightGBM",
    "mlp": "MLP",
    "gru": "GRU",
    "tcn": "TCN",
    "gru_ft": "GRU fine-tuning",
    "ensemble": "Ensemble (ML tốt nhất + DL tốt nhất)",
}


def origin_of(times: pd.DatetimeIndex, origin_hour_utc: int = 23) -> pd.DatetimeIndex:
    """Gốc dự báo của từng giờ đích: mốc 23:00 UTC gần nhất không muộn hơn giờ đó."""
    shift = pd.Timedelta(hours=origin_hour_utc)
    return (times - shift).floor("D") + shift


def horizon_of(times: pd.DatetimeIndex, origin_hour_utc: int = 23) -> np.ndarray:
    """Bước dự báo ``h`` của từng giờ đích: 1 cho giờ ``t0``, ..., 24 cho giờ ``t0+23h``."""
    hours = (times - origin_of(times, origin_hour_utc)) / pd.Timedelta(hours=1)
    return np.asarray(hours).round().astype(int) + 1


def split_of(times: pd.DatetimeIndex, cfg: Config = CFG) -> np.ndarray:
    """Tập của từng giờ đích: ``train``, ``val`` hoặc ``test``."""
    return np.select([times < cfg.val_start, times < cfg.test_start], ["train", "val"], default="test")


def cv_folds(times: pd.DatetimeIndex, cfg: Config = CFG) -> list[tuple[np.ndarray, np.ndarray]]:
    """Các fold cross-validation cửa sổ mở rộng trong 2015-2018.

    Fold ``k`` huấn luyện trên mọi giờ trước ``cut_k`` và kiểm định trên
    ``[cut_k, cut_{k+1})``. Tập kiểm định luôn nằm SAU tập huấn luyện, khác với
    k-fold xáo trộn ngẫu nhiên vốn để tương lai lọt vào huấn luyện.
    """
    cuts = [pd.Timestamp(c, tz="UTC") for c in cfg.cv_cuts] + [cfg.test_start]
    return [(np.asarray(times < a), np.asarray((times >= a) & (times < b))) for a, b in zip(cuts[:-1], cuts[1:])]


# %% Bảng dự báo chuẩn


def forecast_frame(model: str, times: pd.DatetimeIndex, y_pred, data: pd.DataFrame, cfg: Config = CFG) -> pd.DataFrame:
    """Đóng gói dự báo của một mô hình thành bảng chuẩn, mỗi dòng là một giờ đích.

    Cột: ``model``, ``origin`` (gốc dự báo), ``time`` (giờ đích), ``horizon``,
    ``y_true``, ``y_pred``, ``is_imputed`` (giờ đích không phải số đo gốc).
    """
    return pd.DataFrame(
        {
            "model": model,
            "origin": origin_of(times, cfg.origin_hour_utc),
            "time": times,
            "horizon": horizon_of(times, cfg.origin_hour_utc),
            "y_true": data.loc[times, "load"].to_numpy(dtype=float),
            "y_pred": np.asarray(y_pred, dtype=float),
            "is_imputed": data.loc[times, "is_imputed"].to_numpy(dtype=bool),
        }
    )


def save_predictions(frame: pd.DataFrame, split: str, cfg: Config = CFG, subdir: str = "") -> None:
    """Lưu bảng dự báo của một mô hình: ``artifacts/predictions/<split>/<model>.csv``."""
    folder = cfg.predictions_dir / split / subdir
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / f"{frame['model'].iloc[0]}.csv", index=False, float_format="%.2f")


def load_predictions(split: str, cfg: Config = CFG, models: list[str] | None = None, subdir: str = "") -> pd.DataFrame:
    """Đọc bảng dự báo của các mô hình trên một tập (mặc định: mọi mô hình đã lưu)."""
    folder = cfg.predictions_dir / split / subdir
    names = models if models is not None else sorted(p.stem for p in folder.glob("*.csv"))
    frames = [pd.read_csv(folder / f"{name}.csv", parse_dates=["origin", "time"]) for name in names]
    return pd.concat(frames, ignore_index=True)
