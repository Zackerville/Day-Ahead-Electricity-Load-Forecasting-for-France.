"""Test tự động cho các phần dễ sai nhất của pipeline.

Chạy: ``python -m pytest`` từ thư mục gốc. Các test dùng dữ liệu giả lập nhỏ nên không
cần tải dữ liệu thật và chạy xong trong vài giây.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import stats

from src.backtest import cv_folds, forecast_frame, horizon_of, origin_of, split_of
from src.baselines import double_seasonal_filter, holt_winters_forecast, naive_forecast
from src.config import CFG
import src.features as features_module
from src.data import clean, find_gaps, flag_interpolated, flag_repeats, impute_causal
from src.dl import TrainConfig, daily_origins, get_batch, make_dl_data, make_network, parameter_groups, predict_network, set_seed, train_network, training_origins
from src.explain import integrated_gradients
from src.features import all_features, build_features, check_no_leakage
from src.metrics import bootstrap_mae_ci, circular_block_index, dm_test, mae, mape, naive_scale, rmse, score
from src.transfer import count_trainable, fine_tune, pool_sources, repeat_to

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    """Dữ liệu giả lập 120 ngày theo giờ, có chu kỳ ngày và nhiệt độ."""
    rng = np.random.default_rng(0)
    times = pd.date_range("2017-10-01 23:00", periods=120 * 24, freq="h", tz="UTC", name="time")
    hours = np.arange(len(times))
    load = 50000 + 8000 * np.sin(2 * np.pi * hours / 24) + rng.normal(0, 500, len(times))
    return pd.DataFrame(
        {
            "load": load,
            "is_imputed": False,
            "tso_forecast": load + rng.normal(0, 800, len(times)),
            "temp": 10 + 5 * np.sin(2 * np.pi * hours / 24) + rng.normal(0, 1, len(times)),
            "rad_direct": rng.uniform(0, 500, len(times)),
            "rad_diffuse": rng.uniform(0, 200, len(times)),
        },
        index=times,
    )


# ----- Khung đánh giá -----


def test_origin_and_horizon():
    times = pd.DatetimeIndex(["2019-01-01 22:00", "2019-01-01 23:00", "2019-01-02 00:00", "2019-01-02 22:00"], tz="UTC")
    assert list(origin_of(times)) == list(pd.DatetimeIndex(["2018-12-31 23:00", "2019-01-01 23:00", "2019-01-01 23:00", "2019-01-01 23:00"], tz="UTC"))
    assert list(horizon_of(times)) == [24, 1, 2, 24]


def test_split_boundaries():
    times = pd.DatetimeIndex(["2017-12-31 22:00", "2017-12-31 23:00", "2018-12-31 22:00", "2018-12-31 23:00"], tz="UTC")
    assert list(split_of(times, CFG)) == ["train", "val", "val", "test"]


def test_cv_folds_never_train_on_the_future():
    times = pd.date_range(CFG.data_start, CFG.data_end, freq="h", inclusive="left")
    folds = cv_folds(times, CFG)
    assert len(folds) == len(CFG.cv_cuts)
    for train_mask, val_mask in folds:
        assert times[train_mask].max() < times[val_mask].min()  # huấn luyện luôn nằm trước kiểm định
        assert times[val_mask].max() < CFG.test_start  # không fold nào chạm vào tập test


# ----- Làm sạch dữ liệu -----


def test_find_gaps_and_repeats():
    series = pd.Series([1.0, np.nan, np.nan, 4.0, 4.0, 6.0, np.nan], index=pd.date_range("2020-01-01", periods=7, freq="h", tz="UTC"))
    gaps = find_gaps(series)
    assert list(gaps["n_hours"]) == [2, 1]
    assert list(flag_repeats(series)) == [False, False, False, False, True, False, False]


def test_interpolated_values_are_flagged_and_replaced_causally():
    """Giá trị lẻ trong chuỗi số nguyên là dấu vết nội suy của nguồn: phải bị gắn cờ và điền lại chỉ bằng quá khứ."""
    rng = np.random.default_rng(4)
    times = pd.date_range("2020-01-01", periods=300, freq="h", tz="UTC", name="time")
    load = pd.Series(rng.integers(40000, 60000, 300).astype(float), index=times)
    load.iloc[150] = np.floor((2 * load.iloc[149] + load.iloc[152]) / 3) + 0.3333  # hai giờ lẻ liền nhau, như nguồn nội suy
    load.iloc[151] = np.floor((load.iloc[149] + 2 * load.iloc[152]) / 3) + 0.6667
    flags = flag_interpolated(load)
    assert list(np.flatnonzero(flags)) == [150, 151]
    raw = pd.DataFrame({"load": load, "tso_forecast": load, "temp": 10.0, "rad_direct": 0.0, "rad_diffuse": 0.0})
    cleaned = clean(raw, CFG)
    assert cleaned["is_imputed"].sum() == 2
    assert cleaned["load"].iloc[150] == pytest.approx(load.iloc[150 - 24] + load.iloc[149] - load.iloc[149 - 24])
    measured_as_floats = pd.Series(rng.normal(5000, 500, 300), index=times)  # nước ghi phụ tải bằng số thực: không suy ra được gì
    assert not flag_interpolated(measured_as_floats).any()


def test_impute_is_causal():
    """Giá trị được điền không được đổi khi sửa số liệu SAU đoạn thiếu."""
    rng = np.random.default_rng(1)
    series = pd.Series(rng.normal(100, 10, 200), index=pd.date_range("2020-01-01", periods=200, freq="h", tz="UTC"))
    series.iloc[100:105] = np.nan
    changed = series.copy()
    changed.iloc[105:] += 1000
    filled, filled_changed = impute_causal(series), impute_causal(changed)
    assert not filled.isna().any()
    assert np.allclose(filled.iloc[100:105], filled_changed.iloc[100:105])
    expected_first = series.iloc[100 - 24] + (series.iloc[99] - series.iloc[99 - 24])
    assert filled.iloc[100] == pytest.approx(expected_first)


# ----- Chỉ số -----


def test_metrics_by_hand():
    y, f = np.array([100.0, 200.0, 400.0]), np.array([110.0, 180.0, 400.0])
    assert mae(y, f) == pytest.approx(10.0)
    assert rmse(y, f) == pytest.approx(np.sqrt((100 + 400 + 0) / 3))
    assert mape(y, f) == pytest.approx(100 * (0.10 + 0.10 + 0.0) / 3)
    assert naive_scale(pd.Series([1.0, 2.0, 4.0, 7.0]), period=1) == pytest.approx(2.0)


def test_score_ignores_imputed_hours(data):
    times = data.index[:48]
    frame = forecast_frame("m", times, data.loc[times, "load"] + 100, data)
    frame.loc[0, ["y_pred", "is_imputed"]] = [1e9, True]  # một giờ được điền, dự báo sai cực lớn
    assert score(frame)["MAE"] == pytest.approx(100.0)
    assert score(frame)["n_hours"] == 47


def test_dm_test():
    rng = np.random.default_rng(2)
    base = rng.normal(1000, 100, 365)
    assert dm_test(base, base)[1] == 1.0  # hai mô hình giống hệt nhau
    statistic, p_value = dm_test(base, base + rng.normal(50, 20, 365))  # A sai ít hơn B rõ rệt
    assert statistic < 0 and p_value < 0.001
    _, p_same = dm_test(base, base + rng.normal(0, 20, 365))  # khác nhau chỉ do nhiễu
    assert p_same > 0.01


def test_dm_test_without_lags_is_a_paired_t_test():
    """Khi không cộng tự hiệp phương sai (lags = 0), kiểm định DM trùng với kiểm định t ghép cặp của scipy."""
    rng = np.random.default_rng(5)
    a, b = rng.normal(600, 150, 365), rng.normal(620, 150, 365)
    statistic, p_value = dm_test(a, b, lags=0)
    reference = stats.ttest_rel(a, b)
    assert statistic == pytest.approx(reference.statistic) and p_value == pytest.approx(reference.pvalue)


def test_dm_test_is_more_cautious_when_daily_differences_are_correlated():
    """Chênh lệch sai số có tương quan dương giữa các ngày thì chứa ít thông tin hơn: p-value phải lớn hơn so với khi bỏ qua tương quan."""
    rng = np.random.default_rng(6)
    difference = np.zeros(365)
    for t in range(1, 365):  # AR(1) với hệ số 0,6, trung bình hơi lệch khỏi 0
        difference[t] = 0.6 * difference[t - 1] + rng.normal(0, 30)
    difference += 8
    base = rng.normal(600, 100, 365)
    assert dm_test(base + difference, base, lags=7)[1] > 3 * dm_test(base + difference, base, lags=0)[1]


def test_circular_block_bootstrap_samples_every_day_equally():
    counts = np.bincount(circular_block_index(365, 2000, 7, np.random.default_rng(0)).ravel(), minlength=365)
    assert counts.sum() == 365 * 2000
    assert counts.min() / counts.max() > 0.8  # không lấy vòng tròn thì ngày đầu và ngày cuối chỉ được chọn bằng 1/7


def test_bootstrap_ci_contains_point_estimate(data):
    times = data.index[: 60 * 24]
    frame = forecast_frame("m", times, data.loc[times, "load"] + np.random.default_rng(3).normal(0, 300, len(times)), data)
    low, high = bootstrap_mae_ci(frame, n_boot=300)
    assert low < score(frame)["MAE"] < high


# ----- Đặc trưng và mô hình mốc -----


def test_features_do_not_leak(data):
    assert check_no_leakage(data, CFG, min_lag=24)
    assert check_no_leakage(data, CFG, min_lag=48)


@pytest.mark.parametrize("origin", ["2017-10-28 23:00", "2017-10-29 23:00", "2017-12-31 23:00", "2018-01-20 23:00"])
def test_features_do_not_leak_at_special_origins(data, origin):
    """Lặp lại phép thử rò rỉ quanh ngày đổi giờ mùa đông (29/10/2017, ngày địa phương dài 25 giờ) và ngày đầu năm."""
    for min_lag in (24, 48):
        assert check_no_leakage(data, CFG, min_lag=min_lag, t0=pd.Timestamp(origin, tz="UTC"))


def test_leak_check_has_power(data):
    """Phép thử rò rỉ phải phát hiện được một đặc trưng cố tình nhìn vào tương lai."""
    frame, groups = build_features(data, CFG)
    features = all_features(groups)
    origin = frame["origin"].iloc[len(frame) // 2]
    changed = data.copy()
    changed.loc[origin - pd.Timedelta(hours=1), "load"] += 5000  # giờ cuối cùng ĐÃ biết
    frame_changed, _ = build_features(changed, CFG)
    day = frame["origin"] == origin
    assert not frame.loc[day, features].equals(frame_changed.loc[day, features])


@pytest.mark.parametrize("leak", ["lag_23", "rolling_at_target", "centred_window"])
def test_leak_check_catches_a_planted_leak(data, monkeypatch, leak):
    """Cài cố ý ba kiểu rò rỉ thường gặp vào nhóm đặc trưng trễ: phép thử phải báo sai ở cả ba."""
    original = features_module.lag_features

    def leaky(load, min_lag=24):
        f = original(load, min_lag)
        if leak == "lag_23":  # trễ ngắn hơn một ngày: với bước dự báo cuối, giá trị này nằm sau gốc dự báo
            f["leak"] = load.shift(23)
        elif leak == "rolling_at_target":  # trung bình trượt neo tại giờ đích thay vì tại gốc dự báo
            f["leak"] = load.shift(1).rolling(24).mean()
        else:  # cửa sổ lấy cả hai phía của giờ đích
            f["leak"] = load.rolling(5, center=True).mean().shift(24)
        return f

    monkeypatch.setattr(features_module, "lag_features", leaky)
    assert not check_no_leakage(data, CFG, min_lag=24)


def test_naive_and_holt_winters_use_only_the_past(data):
    load, times = data["load"], data.index[60 * 24 : 61 * 24]
    assert np.allclose(naive_forecast(load, times, 24), load.shift(24)[times])
    params = {"alpha": 0.1, "delta": 0.15, "omega": 0.3}
    forecast = holt_winters_forecast(load, times, params, CFG)
    changed = load.copy()
    changed[changed.index >= origin_of(times)[0]] += 9000  # sửa mọi thứ từ gốc dự báo trở đi
    assert np.allclose(forecast, holt_winters_forecast(changed, times, params, CFG))
    assert not np.isnan(forecast).any()


def test_holt_winters_recovers_a_pure_seasonal_signal():
    """Với tín hiệu tuần hoàn thuần túy, dự báo ngày-tới phải gần như trùng khít giá trị thật."""
    times = pd.date_range("2018-01-01 23:00", periods=24 * 7 * 8, freq="h", tz="UTC")
    load = pd.Series(100 + 10 * np.sin(2 * np.pi * np.arange(len(times)) / 24), index=times)
    level, daily, weekly = double_seasonal_filter(load.to_numpy(), 0.1, 0.2, 0.2)
    assert np.isfinite(level).all() and np.isfinite(daily).all() and np.isfinite(weekly).all()
    target = times[-24:]
    forecast = holt_winters_forecast(load, target, {"alpha": 0.1, "delta": 0.2, "omega": 0.2}, CFG)
    assert np.abs(forecast - load[target].to_numpy()).max() < 0.5


# ----- Deep Learning -----


def test_dl_windows_do_not_see_the_target_day(data):
    d = make_dl_data(data, data.index[80 * 24], CFG, device=torch.device("cpu"))
    origin = daily_origins(d, data.index[90 * 24], data.index[-1], CFG)[:1]
    past, future, target, _ = get_batch(d, torch.as_tensor(origin), CFG)
    assert past.shape == (1, CFG.dl_lookback, 7) and future.shape[:2] == (1, CFG.horizon) and target.shape == (1, CFG.horizon)

    changed = data.copy()
    changed.iloc[origin[0] :, changed.columns.get_loc("load")] += 7000  # sửa phụ tải từ gốc dự báo trở đi
    d_changed = make_dl_data(changed, data.index[80 * 24], CFG, device=torch.device("cpu"))
    past_changed, future_changed, target_changed, _ = get_batch(d_changed, torch.as_tensor(origin), CFG)
    assert torch.equal(past, past_changed) and torch.equal(future, future_changed)  # đầu vào không đổi
    assert not torch.equal(target, target_changed)  # chỉ đích thay đổi


def test_training_origins_stay_inside_training_period(data):
    fit_end = data.index[80 * 24]
    d = make_dl_data(data, fit_end, CFG, device=torch.device("cpu"))
    origins = training_origins(d, fit_end, CFG)
    assert origins.min() == CFG.dl_lookback
    assert d.times[origins.max() + CFG.horizon - 1] < fit_end


@pytest.mark.parametrize("name,layers", [("mlp", 2), ("gru", 1), ("tcn", 6)])
def test_network_forecast_ignores_load_after_the_origin(data, name, layers):
    """Kiểm tra đầu-cuối: sửa phụ tải từ một gốc dự báo trở đi thì dự báo của ngày đó không đổi, dự báo của ngày sau phải đổi."""
    fit_end = data.index[80 * 24]
    d = make_dl_data(data, fit_end, CFG, device=CPU)
    origins = daily_origins(d, data.index[90 * 24], data.index[-1], CFG)[:2]
    torch.manual_seed(0)
    model = make_network(TrainConfig(model=name, hidden=8, layers=layers, dropout=0.0), CFG)
    before = predict_network(model, d, origins, CFG)
    changed = data.copy()
    changed.iloc[origins[0] :, changed.columns.get_loc("load")] += 7000
    after = predict_network(model, make_dl_data(changed, fit_end, CFG, device=CPU), origins, CFG)
    assert np.allclose(before[0], after[0])
    assert not np.allclose(before[1], after[1])  # phép thử đủ nhạy: ngày kế tiếp nhìn thấy phụ tải đã sửa


@pytest.mark.parametrize("name,layers", [("mlp", 2), ("gru", 1), ("tcn", 6)])
def test_networks_output_shape_and_gradients(name, layers):
    model = make_network(TrainConfig(model=name, hidden=16, layers=layers), CFG)
    past, future = torch.randn(3, CFG.dl_lookback, 7), torch.randn(3, CFG.horizon, 13)
    output = model(past, future)
    assert output.shape == (3, CFG.horizon)
    output.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_tcn_is_causal():
    """Đầu ra của khối tích chập tại giờ t không được đổi khi sửa các giờ sau t."""
    model = make_network(TrainConfig(model="tcn", hidden=8, layers=6, dropout=0.0), CFG).eval()
    x = torch.randn(1, 7, CFG.dl_lookback)
    changed = x.clone()
    changed[..., 100:] += 5.0
    assert torch.allclose(model.encoder(x)[..., :100], model.encoder(changed)[..., :100], atol=1e-6)


def test_integrated_gradients_completeness():
    """Tổng các điểm đóng góp phải bằng chênh lệch giữa đầu ra thật và đầu ra tại đầu vào nền."""
    torch.manual_seed(0)
    model = make_network(TrainConfig(model="gru", hidden=16, layers=1, dropout=0.0), CFG).eval()
    past, future = torch.randn(2, CFG.dl_lookback, 7), torch.randn(2, CFG.horizon, 13)
    attr_past, attr_future = integrated_gradients(model, past, future, steps=64)
    with torch.no_grad():
        difference = model(past, future).sum(dim=1) - model(torch.zeros_like(past), torch.zeros_like(future)).sum(dim=1)
    total = attr_past.sum(dim=(1, 2)) + attr_future.sum(dim=(1, 2))
    assert torch.allclose(total, difference, rtol=0.05, atol=0.05)


# ----- Học chuyển giao và fine-tuning -----


@pytest.fixture(scope="module")
def sources(data):
    """Hai "nước nguồn" giả lập, khác nhau về độ lớn phụ tải, múi giờ và lịch nghỉ."""
    small = data.copy()
    small["load"] = 0.1 * small["load"] + 1000
    return {"DE": (data, replace(CFG, country="DE", tz_local="Europe/Berlin")), "PT": (small, replace(CFG, country="PT", tz_local="Europe/Lisbon"))}


def test_pooled_windows_stay_inside_one_country_and_one_period(data, sources):
    val_start, fit_end = data.index[70 * 24], data.index[90 * 24]
    pooled, train, val = pool_sources(sources, fit_end, CFG, CPU, val_start=val_start)
    n = len(data)
    for origins in (train, val):  # cửa sổ quá khứ và cửa sổ đích của một gốc nằm trọn trong một nước
        assert ((origins - CFG.dl_lookback) // n == origins // n).all()
        assert ((origins + CFG.horizon - 1) // n == origins // n).all()
    assert (pooled.times[train + CFG.horizon - 1] < val_start).all()  # đích huấn luyện nằm trước giai đoạn validation
    assert (pooled.times[val] >= val_start).all() and (pooled.times[val + CFG.horizon - 1] < fit_end).all()
    for k in range(len(sources)):  # mỗi nước được chuẩn hóa bằng thống kê của chính nó trong giai đoạn huấn luyện
        block = pooled.load[k * n : k * n + 70 * 24]
        assert abs(block.mean().item()) < 1e-3 and abs(block.std().item() - 1) < 1e-3


def test_frozen_blocks_do_not_change(data):
    fit_end = data.index[80 * 24]
    d = make_dl_data(data, fit_end, CFG, device=CPU)
    origins = training_origins(d, fit_end, CFG)[:64]
    tc = TrainConfig(model="gru", hidden=8, layers=1, dropout=0.0, lr=1e-2)
    torch.manual_seed(1)
    start = {name: tensor.clone() for name, tensor in make_network(tc, CFG).state_dict().items()}
    model, _ = fine_tune(tc, "freeze_encoder", 1.0, start, d, origins, seed=0, cfg=CFG, replay_lr=[1e-2, 1e-2])
    after = model.state_dict()
    assert all(torch.equal(after[name], start[name]) for name in start if name.startswith("encoder."))
    assert all(not torch.equal(after[name], start[name]) for name in start if name.startswith(("decoder.", "head.")))
    assert 0 < count_trainable(model) < sum(p.numel() for p in model.parameters())


def test_layerwise_learning_rates():
    model = make_network(TrainConfig(model="gru", hidden=8, layers=1), CFG)
    groups, scales = parameter_groups(model, 1e-3, lr_scale={"encoder": 0.1, "decoder": 0.3})
    assert scales == [0.1, 0.3, 1.0]
    assert [group["lr"] for group in groups] == pytest.approx([1e-4, 3e-4, 1e-3])
    assert sum(len(group["params"]) for group in groups) == len(list(model.parameters()))
    groups, scales = parameter_groups(model, 1e-3)  # mặc định: một nhóm duy nhất chứa mọi tham số
    assert scales == [1.0] and len(groups[0]["params"]) == len(list(model.parameters()))


def test_training_from_given_weights_matches_training_from_scratch(data):
    """Đường đi của fine-tuning không được làm lệch vòng lặp huấn luyện: xuất phát từ đúng trọng số khởi tạo của một seed phải cho đúng kết quả của seed đó."""
    fit_end = data.index[80 * 24]
    d = make_dl_data(data, fit_end, CFG, device=CPU)
    origins = training_origins(d, fit_end, CFG)[:300]
    tc = TrainConfig(model="gru", hidden=8, layers=1, dropout=0.1)
    scratch, _ = train_network(tc, d, origins, None, seed=7, cfg=CFG, replay_lr=[1e-3, 5e-4])
    set_seed(7)
    initial = {name: tensor.clone() for name, tensor in make_network(tc, CFG).state_dict().items()}
    resumed, _ = train_network(tc, d, origins, None, seed=7, cfg=CFG, replay_lr=[1e-3, 5e-4], init_state=initial)
    for (name, a), b in zip(scratch.state_dict().items(), resumed.state_dict().values()):
        assert torch.equal(a, b), name


def test_low_data_setup_uses_only_the_allowed_window(data):
    fit_start, fit_end = data.index[50 * 24], data.index[80 * 24]
    d = make_dl_data(data, fit_end, CFG, device=CPU, fit_start=fit_start)
    window = data.loc[(data.index >= fit_start) & (data.index < fit_end), "load"]
    assert d.load_mean == pytest.approx(window.mean()) and d.load_std == pytest.approx(window.std())
    origins = training_origins(d, fit_end, CFG, fit_start=fit_start)
    assert d.times[origins.min() - CFG.dl_lookback] == fit_start  # cửa sổ quá khứ đầu tiên bắt đầu đúng tại mốc
    assert d.times[origins.max() + CFG.horizon - 1] < fit_end
    repeated = repeat_to(origins, 1000)
    assert len(repeated) == 1000 and set(repeated) == set(origins)
