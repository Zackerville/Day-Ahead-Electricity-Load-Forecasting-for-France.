"""Cấu hình trung tâm: đường dẫn, mốc thời gian, seed và ngân sách tính toán.

Mọi hằng số của bài toán nằm ở đây để các bước sau không tự đặt số riêng.
Đổi chế độ chạy bằng biến môi trường ``STLF_MODE`` (``full`` hoặc ``fast``),
hoặc sửa trực tiếp biến ``MODE`` bên dưới khi chạy trong notebook.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# %% Chế độ chạy và ngân sách tính toán


@dataclass(frozen=True)
class Budget:
    """Ngân sách tính toán của một chế độ chạy."""

    n_trials_ridge: int  # số lần thử Optuna cho Ridge
    n_trials_rf: int  # ... cho Random Forest
    n_trials_xgb: int  # ... cho XGBoost
    n_trials_lgbm: int  # ... cho LightGBM (dùng chung cho random search và TPE)
    n_trials_dl: int  # số lần thử Optuna cho mỗi mạng nơ-ron
    dl_max_epochs: int  # số epoch tối đa khi huấn luyện mạng
    dl_patience: int  # số epoch chờ trước khi early stopping
    dl_seeds: tuple[int, ...]  # các seed dùng cho mô hình DL cuối cùng
    pretrain_max_epochs: int  # số epoch tối đa khi huấn luyện trước trên các nước nguồn
    finetune_lr_factors: tuple[float, ...]  # các mức learning rate thử khi fine-tuning (nhân với lr gốc)
    low_data_months: tuple[int, ...]  # số tháng dữ liệu Pháp trong thí nghiệm "ít dữ liệu" (mức đầy đủ 36 tháng lấy lại từ kết quả đã có)
    n_boot: int  # số lần lấy mẫu bootstrap cho khoảng tin cậy
    shap_rows: int  # số dòng dùng để tính SHAP
    ig_samples: int  # số mẫu dùng để tính Integrated Gradients


BUDGETS = {
    # "full": tái lập kết quả trong báo cáo.
    "full": Budget(
        n_trials_ridge=15,
        n_trials_rf=10,
        n_trials_xgb=30,
        n_trials_lgbm=40,
        n_trials_dl=10,
        dl_max_epochs=50,
        dl_patience=6,
        dl_seeds=(42, 43, 44),
        pretrain_max_epochs=40,
        finetune_lr_factors=(1.0, 0.3),
        low_data_months=(1, 3, 12),
        n_boot=2000,
        shap_rows=3000,
        ig_samples=128,
    ),
    # "fast": chạy thử nhanh để kiểm tra pipeline, kết quả KHÔNG dùng để báo cáo.
    "fast": Budget(
        n_trials_ridge=3,
        n_trials_rf=2,
        n_trials_xgb=3,
        n_trials_lgbm=4,
        n_trials_dl=2,
        dl_max_epochs=4,
        dl_patience=2,
        dl_seeds=(42,),
        pretrain_max_epochs=2,
        finetune_lr_factors=(0.3,),
        low_data_months=(3,),
        n_boot=200,
        shap_rows=300,
        ig_samples=16,
    ),
}

MODE = os.environ.get("STLF_MODE", "full")

# %% Thư mục gốc và cấu hình bài toán


def find_project_root() -> Path:
    """Tìm thư mục gốc của dự án.

    Thứ tự ưu tiên: biến môi trường ``STLF_ROOT``; thư mục cha gần nhất chứa
    ``src/config.py``; nếu không thấy (ví dụ chạy notebook trên Colab) thì dùng
    thư mục làm việc hiện tại.
    """
    env = os.environ.get("STLF_ROOT")
    if env:
        return Path(env).resolve()
    start = Path(globals().get("__file__", Path.cwd() / "_")).resolve().parent
    for folder in (start, *start.parents):
        if (folder / "src" / "config.py").exists():
            return folder
    return Path.cwd().resolve()


def _utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


@dataclass(frozen=True)
class Config:
    """Toàn bộ tham số của bài toán. Mọi mốc thời gian đều là UTC."""

    root: Path
    mode: str = "full"

    # --- Dữ liệu ---
    country: str = "FR"
    tz_local: str = "Europe/Paris"

    # --- Giao thức dự báo ---
    # Gốc dự báo t0 là 23:00 UTC mỗi ngày (00:00 giờ Pháp mùa đông, 01:00 mùa hè).
    # Tại t0 mô hình dự báo 24 giờ t0 .. t0+23h, chỉ dùng phụ tải đến hết t0-1h.
    origin_hour_utc: int = 23
    horizon: int = 24

    # --- Chia tập theo GIỜ ĐÍCH: [start, end) ---
    data_start: pd.Timestamp = _utc("2014-12-31 23:00")
    val_start: pd.Timestamp = _utc("2017-12-31 23:00")
    test_start: pd.Timestamp = _utc("2018-12-31 23:00")
    data_end: pd.Timestamp = _utc("2019-12-31 23:00")

    # Cross-validation cửa sổ mở rộng trong 2015-2018: fold k huấn luyện trên
    # [data_start, cut_k) và kiểm định trên [cut_k, cut_{k+1}); fold cuối kết thúc tại test_start.
    cv_cuts: tuple[str, ...] = (
        "2016-12-31 23:00",
        "2017-06-30 23:00",
        "2017-12-31 23:00",
        "2018-06-30 23:00",
    )

    # --- Feature engineering ---
    hdd_base: float = 15.0  # °C, dưới ngưỡng này phụ tải tăng do sưởi (xem EDA)
    cdd_base: float = 20.0  # °C, trên ngưỡng này phụ tải tăng do làm mát (xem EDA)
    naive_period: int = 24  # chu kỳ của mô hình naive dùng làm thang đo MASE

    # --- Deep Learning ---
    dl_lookback: int = 168  # số giờ quá khứ đưa vào mạng
    dl_batch_size: int = 256

    # --- Học chuyển giao (bước 7) ---
    # Các nước nguồn để huấn luyện trước: mã nước và múi giờ. Tiêu chí chọn: có đủ phụ tải
    # (thiếu dưới 0,05% số giờ trong 2015-2019) và có thời tiết trong cùng bộ dữ liệu OPSD.
    source_countries: tuple[tuple[str, str], ...] = (
        ("AT", "Europe/Vienna"),
        ("BE", "Europe/Brussels"),
        ("DE", "Europe/Berlin"),
        ("ES", "Europe/Madrid"),
        ("IT", "Europe/Rome"),
        ("NL", "Europe/Amsterdam"),
        ("PL", "Europe/Warsaw"),
        ("PT", "Europe/Lisbon"),
    )
    # Mốc tách train/validation của giai đoạn huấn luyện trước (nửa cuối 2017 làm validation).
    pretrain_cut: pd.Timestamp = _utc("2017-06-30 23:00")
    # Khi huấn luyện trước, lấy gốc dự báo cách nhau 5 giờ. Các cửa sổ liền nhau trùng nhau
    # 167/168 giờ nên bỏ bớt ít mất thông tin, mà một epoch trên 8 nước nhanh gấp 5 lần.
    # 5 và 24 nguyên tố cùng nhau, nên các gốc được giữ lại vẫn rơi đều vào mọi giờ trong ngày.
    pretrain_stride: int = 5

    # --- Khác ---
    seed: int = 42
    n_jobs: int = 8  # số luồng cho các mô hình cây

    @property
    def budget(self) -> Budget:
        return BUDGETS[self.mode]

    # --- Đường dẫn ---
    @property
    def raw_dir(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def processed_path(self) -> Path:
        return self.root / "data" / "processed" / "fr_hourly_2015_2019.csv"

    @property
    def results_dir(self) -> Path:
        return self.root / "artifacts" / "results"

    @property
    def predictions_dir(self) -> Path:
        return self.root / "artifacts" / "predictions"

    @property
    def models_dir(self) -> Path:
        return self.root / "artifacts" / "models"

    @property
    def figures_dir(self) -> Path:
        return self.root / "artifacts" / "figures"

    def ensure_dirs(self) -> None:
        """Tạo các thư mục đầu ra nếu chưa có."""
        for folder in (
            self.raw_dir,
            self.processed_path.parent,
            self.results_dir,
            self.predictions_dir,
            self.models_dir,
            self.figures_dir,
        ):
            folder.mkdir(parents=True, exist_ok=True)


CFG = Config(root=find_project_root(), mode=MODE)
CFG.ensure_dirs()
