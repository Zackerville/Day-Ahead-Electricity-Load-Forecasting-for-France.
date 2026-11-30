"""Kiểm tra chéo các kết quả đã lưu trong ``artifacts/``.

Mỗi con số được tính lại bằng numpy/pandas thuần từ file dự báo và file dữ liệu đã làm
sạch, KHÔNG dùng các hàm trong ``src.metrics``, rồi so với bảng kết quả. Mục đích là bắt
những lỗi ở khâu đánh giá mà test trên dữ liệu giả lập không thấy: mô hình được chấm
trên những tập giờ khác nhau, giá trị thật bị lệch, ensemble không phải trung bình của
các thành viên, ...

Các test này cần kết quả của một lần chạy pipeline (``python main.py``). Nếu chưa có,
chúng tự được bỏ qua. File dự báo không nằm trong repo nên trên một bản sao mới, phải
chạy pipeline trước.
"""

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.config import CFG

RESULTS = CFG.results_dir
ML_NAMES = ["ridge", "rf", "xgb", "lgbm"]
NETWORK_NAMES = ["mlp", "gru", "tcn", "gru_ft"]
TOLERANCE = 0.02  # MW: dự báo được lưu với hai chữ số thập phân

ready = (RESULTS / "09_test_scores.csv").exists() and (CFG.predictions_dir / "test").exists() and CFG.processed_path.exists()
pytestmark = pytest.mark.skipif(not ready, reason="chưa có kết quả của pipeline để kiểm tra")


def read_predictions(split: str, subdir: str = "") -> dict[str, pd.DataFrame]:
    folder = CFG.predictions_dir / split / subdir
    return {path.stem: pd.read_csv(path, parse_dates=["origin", "time"]) for path in sorted(folder.glob("*.csv"))}


@pytest.fixture(scope="module")
def truth() -> pd.DataFrame:
    return pd.read_csv(CFG.processed_path, parse_dates=["time"], index_col="time")


@pytest.fixture(scope="module")
def test_predictions() -> dict[str, pd.DataFrame]:
    return read_predictions("test")


@pytest.fixture(scope="module")
def scores() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "09_test_scores.csv", index_col=0)


def daily_mae(frame: pd.DataFrame) -> pd.Series:
    valid = frame[~frame["is_imputed"] & frame["y_pred"].notna()]
    return (valid["y_true"] - valid["y_pred"]).abs().groupby(valid["origin"]).mean()


def test_every_scored_model_has_a_prediction_file(test_predictions, scores):
    assert set(scores.index) == set(test_predictions)


def test_all_models_forecast_exactly_the_test_year(test_predictions):
    expected = pd.date_range(CFG.test_start, CFG.data_end, freq="h", inclusive="left")
    for name, frame in test_predictions.items():
        assert pd.DatetimeIndex(frame["time"]).equals(expected), name
        assert (frame["origin"].dt.hour == CFG.origin_hour_utc).all(), name
        hours_ahead = (frame["time"] - frame["origin"]) / pd.Timedelta(hours=1)
        assert ((hours_ahead >= 0) & (hours_ahead <= 23)).all(), name  # giờ đích nằm trong 24 giờ sau gốc dự báo
        assert (frame["horizon"] == hours_ahead + 1).all(), name


def test_validation_predictions_stay_inside_the_validation_year():
    for name, frame in read_predictions("val").items():
        assert frame["time"].min() >= CFG.val_start and frame["time"].max() < CFG.test_start, name


def test_stored_truth_matches_the_cleaned_data(test_predictions, truth):
    for name, frame in test_predictions.items():
        reference = truth.loc[frame["time"]]
        assert np.abs(frame["y_true"].to_numpy() - reference["load"].to_numpy()).max() < TOLERANCE, name
        assert (frame["is_imputed"].to_numpy() == reference["is_imputed"].to_numpy()).all(), name


def test_scores_recomputed_from_prediction_files(test_predictions, scores):
    for name, frame in test_predictions.items():
        valid = frame[~frame["is_imputed"] & frame["y_pred"].notna()]
        error = valid["y_true"].to_numpy() - valid["y_pred"].to_numpy()
        assert np.abs(error).mean() == pytest.approx(scores.loc[name, "MAE"], abs=TOLERANCE), name
        assert np.sqrt((error**2).mean()) == pytest.approx(scores.loc[name, "RMSE"], abs=TOLERANCE), name
        assert 100 * (np.abs(error) / valid["y_true"].to_numpy()).mean() == pytest.approx(scores.loc[name, "MAPE"], abs=1e-4), name
        assert len(valid) == scores.loc[name, "n_hours"], name


def test_all_models_are_scored_on_the_same_hours(test_predictions, scores):
    assert scores["n_hours"].nunique() == 1
    reference = None
    for name, frame in test_predictions.items():
        scored = frame.loc[~frame["is_imputed"] & frame["y_pred"].notna(), "time"].to_numpy()
        reference = scored if reference is None else reference
        assert np.array_equal(scored, reference), name


def test_mase_uses_the_naive_error_on_the_training_period(truth, scores):
    with open(RESULTS / "03_baseline_params.json", encoding="utf-8") as source:
        scale = json.load(source)["mase_scale"]
    train = truth[truth.index < CFG.val_start]
    load = train["load"].where(~train["is_imputed"]).to_numpy()
    assert np.nanmean(np.abs(load[24:] - load[:-24])) == pytest.approx(scale)
    assert np.allclose(scores["MASE"], scores["MAE"] / scale)


def test_naive_forecast_is_the_load_one_day_earlier(test_predictions, truth):
    frame = test_predictions["naive_24h"]
    yesterday = truth["load"].reindex(frame["time"] - pd.Timedelta(hours=24)).to_numpy()
    assert np.abs(frame["y_pred"].to_numpy() - yesterday).max() < TOLERANCE


def test_ensemble_is_the_mean_of_the_two_models_chosen_on_validation(test_predictions):
    validation = pd.read_csv(RESULTS / "07_all_val.csv", index_col=0)["MAE"]
    members = [validation[ML_NAMES].idxmin(), validation[NETWORK_NAMES].idxmin()]
    mean = (test_predictions[members[0]]["y_pred"] + test_predictions[members[1]]["y_pred"]) / 2
    assert np.abs(test_predictions["ensemble"]["y_pred"] - mean).max() < TOLERANCE


def test_network_forecast_is_the_mean_of_its_seed_runs(test_predictions):
    seed_runs = read_predictions("test", "seeds")
    for name in NETWORK_NAMES:
        runs = [frame["y_pred"].to_numpy() for run, frame in seed_runs.items() if run.rsplit("_s", 1)[0] == name]
        assert runs, name
        assert np.abs(test_predictions[name]["y_pred"].to_numpy() - np.mean(runs, axis=0)).max() < TOLERANCE, name


def test_confidence_intervals_contain_the_point_estimate(scores):
    assert ((scores["MAE CI thấp"] < scores["MAE"]) & (scores["MAE"] < scores["MAE CI cao"])).all()


def newey_west_p_value(difference: np.ndarray, lags: int = 7) -> float:
    """p-value hai phía của kiểm định "trung bình bằng 0" với phương sai Newey-West (trọng số Bartlett), viết lại độc lập."""
    n = len(difference)
    centered = difference - difference.mean()
    autocovariance = [float(centered[k:] @ centered[: n - k]) / n for k in range(lags + 1)]
    long_run = autocovariance[0] + 2 * sum((1 - k / (lags + 1)) * autocovariance[k] for k in range(1, lags + 1))
    statistic = difference.mean() / np.sqrt(long_run * n / (n - 1) / n)
    return float(2 * stats.t.sf(abs(statistic), df=n - 1))


def test_dm_p_values_recomputed_independently(test_predictions):
    table = pd.read_csv(RESULTS / "09_dm_pvalues.csv", index_col=0)
    daily = pd.DataFrame({name: daily_mae(test_predictions[name]) for name in table.index}).dropna()
    for a in table.index[:4]:
        for b in table.columns:
            if a != b:
                expected = newey_west_p_value((daily[a] - daily[b]).to_numpy())
                assert np.log10(table.loc[a, b]) == pytest.approx(np.log10(expected), abs=0.01), (a, b)


def test_summary_table_is_consistent_with_the_scores(scores):
    summary = pd.read_csv(RESULTS / "09_summary.csv", index_col=0)
    naive, reference = scores.loc["naive_24h", "MAE"], scores.loc["tso", "MAE"]
    assert np.allclose(summary["MAE (MW)"], scores["MAE"])
    assert np.allclose(summary["giảm so với naive 24 giờ (%)"], 100 * (1 - scores["MAE"] / naive))
    assert np.allclose(summary["so với dự báo vận hành (%)"], 100 * (scores["MAE"] / reference - 1))
