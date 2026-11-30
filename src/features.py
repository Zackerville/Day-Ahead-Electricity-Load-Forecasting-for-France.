"""Bước 4 - Feature engineering không rò rỉ dữ liệu.

Mỗi dòng của bảng đặc trưng ứng với một GIỜ ĐÍCH cần dự báo. Năm nhóm đặc trưng:

- ``calendar``  lịch của giờ đích (giờ, thứ, tháng, ngày trong năm, giờ mùa hè, mã hóa sin/cos);
- ``holiday``   ngày lễ Pháp, ngày trước và sau lễ, ngày bắc cầu, tuần cuối năm;
- ``lag``       phụ tải cùng giờ của những ngày trước;
- ``origin``    thống kê của phụ tải tính đến giờ cuối cùng đã biết trước gốc dự báo;
- ``weather``   nhiệt độ, độ-ngày sưởi và làm mát, quán tính nhiệt, bức xạ, và mức thay
  đổi của chúng so với hôm trước.

Nguyên tắc chống rò rỉ: với một ngày dự báo có gốc ``t0``, mọi đặc trưng lấy từ phụ
tải chỉ dùng giá trị tại thời điểm không muộn hơn ``t0 - 1h``. Tham số ``min_lag``
(mặc định 24 giờ) là độ trễ tối thiểu của thông tin phụ tải; đặt 48 để mô phỏng
tình huống thận trọng hơn, khi số đo của ngày liền trước chưa kịp về.
"""

import holidays
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.backtest import forecast_frame, horizon_of, origin_of, split_of
from src.config import CFG, Config
from src.data import load_processed
from src.metrics import score
from src.plots import BLUE, FIG_W, ORANGE, plt, save_fig, save_table, show_table

# %% Nhóm lịch và ngày lễ


def calendar_features(times: pd.DatetimeIndex, cfg: Config = CFG) -> pd.DataFrame:
    """Đặc trưng lịch của giờ đích, tính theo giờ địa phương.

    Giờ, thứ, ngày trong năm là đại lượng tuần hoàn (23 giờ kề 0 giờ) nên có thêm
    cặp sin/cos; mô hình tuyến tính và mạng nơ-ron cần dạng này, mô hình cây thì không.
    """
    local = times.tz_convert(cfg.tz_local)
    hour, dow, doy = local.hour, local.day_of_week, local.day_of_year
    f = pd.DataFrame(index=times)
    f["horizon"] = horizon_of(times, cfg.origin_hour_utc)
    f["hour"] = hour
    f["dow"] = dow
    f["month"] = local.month
    f["doy"] = doy
    f["is_weekend"] = (dow >= 5).astype(int)
    # Giờ mùa hè: độ lệch so với UTC khác độ lệch của một ngày giữa mùa đông. Cùng một bước
    # dự báo (cùng giờ UTC) ứng với hai giờ địa phương khác nhau tùy mùa.
    winter_offset = pd.Timestamp("2015-01-15", tz=cfg.tz_local).utcoffset()
    f["is_dst"] = ((local.tz_localize(None) - times.tz_localize(None)) != winter_offset).astype(int)
    for name, value, period in (("hour", hour, 24), ("dow", dow, 7), ("doy", doy, 365.25)):
        f[f"{name}_sin"] = np.sin(2 * np.pi * value / period)
        f[f"{name}_cos"] = np.cos(2 * np.pi * value / period)
    return f


def holiday_index(times: pd.DatetimeIndex, cfg: Config = CFG) -> pd.DatetimeIndex:
    """Danh sách ngày lễ toàn quốc của Pháp phủ hết phạm vi thời gian của dữ liệu."""
    years = range(times[0].year - 1, times[-1].year + 2)
    return pd.DatetimeIndex(sorted(holidays.country_holidays(cfg.country, years=years).keys()))


def local_day(times: pd.DatetimeIndex, cfg: Config = CFG) -> pd.DatetimeIndex:
    """Ngày theo giờ địa phương (không kèm múi giờ) của từng thời điểm."""
    return times.tz_convert(cfg.tz_local).tz_localize(None).normalize()


def offday_flag(times: pd.DatetimeIndex, holiday_days: pd.DatetimeIndex, cfg: Config = CFG) -> np.ndarray:
    """1 nếu thời điểm rơi vào ngày nghỉ (cuối tuần hoặc ngày lễ), ngược lại 0."""
    day = local_day(times, cfg)
    return ((day.day_of_week >= 5) | day.isin(holiday_days)).astype(int)


def holiday_features(times: pd.DatetimeIndex, cfg: Config = CFG, min_lag: int = 24) -> pd.DataFrame:
    """Đặc trưng ngày lễ của giờ đích và của các ngày mà đặc trưng trễ tham chiếu tới.

    ``lag_d_offday`` và ``lag_w_offday`` cho mô hình biết ngày được dùng làm tham
    chiếu (hôm trước, tuần trước) có phải ngày nghỉ không: nếu có, giá trị trễ thấp
    bất thường và không nên tin như ngày thường.
    """
    holiday_days = holiday_index(times, cfg)
    day = local_day(times, cfg)
    one_day = pd.Timedelta(days=1)
    is_holiday = day.isin(holiday_days)
    tomorrow_holiday = (day + one_day).isin(holiday_days)
    yesterday_holiday = (day - one_day).isin(holiday_days)
    f = pd.DataFrame(index=times)
    f["is_holiday"] = is_holiday.astype(int)
    f["is_holiday_eve"] = tomorrow_holiday.astype(int)
    f["is_holiday_after"] = yesterday_holiday.astype(int)
    # Ngày bắc cầu: thứ Sáu sau lễ thứ Năm, hoặc thứ Hai trước lễ thứ Ba.
    f["is_bridge"] = (((day.day_of_week == 4) & yesterday_holiday) | ((day.day_of_week == 0) & tomorrow_holiday)).astype(int)
    f["is_year_end"] = ((day.month == 12) & (day.day >= 24)).astype(int)
    f["is_offday"] = offday_flag(times, holiday_days, cfg)
    f["lag_d_offday"] = offday_flag(times - pd.Timedelta(hours=min_lag), holiday_days, cfg)
    f["lag_w_offday"] = offday_flag(times - pd.Timedelta(hours=168), holiday_days, cfg)
    return f


# %% Nhóm trễ và nhóm thống kê tại gốc dự báo


def lag_features(load: pd.Series, min_lag: int = 24) -> pd.DataFrame:
    """Phụ tải cùng giờ của những ngày trước (độ trễ tính từ giờ đích).

    Vì giờ đích cách gốc dự báo nhiều nhất 23 giờ, mọi độ trễ từ 24 giờ trở lên đều
    trỏ về thời điểm trước gốc dự báo, tức là đã biết lúc ra dự báo.
    """
    d = min_lag
    f = pd.DataFrame(index=load.index)
    for lag in (d, d + 24, d + 48, 168, 336):
        f[f"load_lag{lag}"] = load.shift(lag)
    # Trung bình cùng giờ của 7 ngày gần nhất đã biết: mức nền, ít nhiễu hơn một ngày đơn lẻ.
    f["load_mean7d"] = sum(load.shift(d + 24 * k) for k in range(7)) / 7
    # Xu hướng ngày-trên-ngày quan sát gần nhất.
    f["load_diff_d"] = load.shift(d) - load.shift(d + 24)
    # Giá trị tuần trước, hiệu chỉnh bằng mức chênh tuần-trên-tuần quan sát gần nhất:
    # nếu ngày gần nhất cao hơn cùng thứ tuần trước 3 GW thì hôm nay nhiều khả năng cũng vậy.
    f["load_wow_adj"] = load.shift(168) + load.shift(d) - load.shift(d + 168)
    return f


def origin_features(load: pd.Series, cfg: Config = CFG, min_lag: int = 24) -> pd.DataFrame:
    """Thống kê của phụ tải tính đến giờ cuối cùng đã biết, giống nhau cho cả 24 giờ đích của một ngày.

    Thống kê trượt được NEO tại giờ cuối cùng đã biết (``t0 - 1h``), không neo tại giờ
    đích. Neo tại giờ đích là lỗi rò rỉ thường gặp: trung bình 24 giờ gần nhất của giờ
    đích thứ 10 sẽ chứa 9 giờ của chính ngày đang dự báo.
    """
    times = load.index
    last_known = origin_of(times, cfg.origin_hour_utc) - pd.Timedelta(hours=1 + min_lag - 24)

    def at_last_known(series: pd.Series) -> np.ndarray:
        return series.reindex(last_known).to_numpy()

    f = pd.DataFrame(index=times)
    f["org_last"] = at_last_known(load)
    f["org_delta24"] = at_last_known(load - load.shift(24))
    f["org_mean24"] = at_last_known(load.rolling(24).mean())
    f["org_min24"] = at_last_known(load.rolling(24).min())
    f["org_max24"] = at_last_known(load.rolling(24).max())
    f["org_mean168"] = at_last_known(load.rolling(168).mean())
    return f


# %% Nhóm thời tiết


def weather_features(data: pd.DataFrame, cfg: Config = CFG, min_lag: int = 24) -> pd.DataFrame:
    """Đặc trưng thời tiết của giờ đích.

    Giả định: thời tiết của ngày dự báo được coi là biết trước (dùng số thực đo thay
    cho bản tin dự báo thời tiết). Kết quả vì thế lạc quan hơn vận hành thật; bước
    đánh giá có so sánh với phiên bản không dùng thời tiết.
    """
    temp = data["temp"]
    f = pd.DataFrame(index=data.index)
    f["temp"] = temp
    # Độ-ngày sưởi/làm mát: phụ tải gần như tuyến tính theo mức nhiệt độ vượt ngưỡng.
    f["hdd"] = (cfg.hdd_base - temp).clip(lower=0)
    f["cdd"] = (temp - cfg.cdd_base).clip(lower=0)
    # Quán tính nhiệt: tòa nhà nóng lên và nguội đi chậm nên nhiệt độ các giờ trước vẫn có tác dụng.
    f["temp_ewm"] = temp.ewm(halflife=24).mean()
    f["temp_mean24"] = temp.rolling(24).mean()
    # Chênh nhiệt độ so với thời điểm của các giá trị trễ: giải thích vì sao hôm nay khác hôm trước.
    f["temp_diff_d"] = temp - temp.shift(min_lag)
    f["temp_diff_w"] = temp - temp.shift(168)
    f["rad_direct"] = data["rad_direct"]
    f["rad_total"] = data["rad_direct"] + data["rad_diffuse"]
    # Thay đổi so với thời điểm của giá trị trễ gần nhất, tính trên chính các đại lượng tác
    # động tới phụ tải: mức sưởi, mức làm mát, nhiệt độ có quán tính, và bức xạ (trời nắng hơn
    # hôm qua thì điện mặt trời mái nhà phát nhiều hơn, phụ tải đo trên lưới thấp hơn). Nhóm
    # này được thêm sau khi cross-validation cho thấy nó giảm sai số ở cả ba loại mô hình.
    f["hdd_diff_d"] = f["hdd"] - f["hdd"].shift(min_lag)
    f["cdd_diff_d"] = f["cdd"] - f["cdd"].shift(min_lag)
    f["temp_ewm_diff_d"] = f["temp_ewm"] - f["temp_ewm"].shift(min_lag)
    f["rad_diff_d"] = f["rad_total"] - f["rad_total"].shift(min_lag)
    return f


# %% Ghép bảng đặc trưng

META_COLUMNS = ["origin", "split", "y", "is_imputed"]

# Năm đặc trưng được thêm ở vòng cải thiện thứ hai (bước 5 đo lại đóng góp của chúng).
ADDED_FEATURES = ["is_dst", "hdd_diff_d", "cdd_diff_d", "temp_ewm_diff_d", "rad_diff_d"]


def build_features(data: pd.DataFrame, cfg: Config = CFG, min_lag: int = 24) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Dựng bảng đặc trưng cho mọi giờ đích.

    Trả về ``(frame, groups)``. ``frame`` có chỉ số là giờ đích, gồm các cột mô tả
    (``origin``, ``split``, ``y``, ``is_imputed``) và các cột đặc trưng; ``groups`` ánh
    xạ tên nhóm sang danh sách cột của nhóm đó.
    """
    times = data.index
    parts = {
        "calendar": calendar_features(times, cfg),
        "holiday": holiday_features(times, cfg, min_lag),
        "lag": lag_features(data["load"], min_lag),
        "origin": origin_features(data["load"], cfg, min_lag),
        "weather": weather_features(data, cfg, min_lag),
    }
    meta = pd.DataFrame(
        {
            "origin": origin_of(times, cfg.origin_hour_utc),
            "split": split_of(times, cfg),
            "y": data["load"].to_numpy(),
            "is_imputed": data["is_imputed"].to_numpy(),
        },
        index=times,
    )
    frame = pd.concat([meta, *parts.values()], axis=1)
    groups = {name: list(part.columns) for name, part in parts.items()}
    return frame, groups


def all_features(groups: dict[str, list[str]], names: list[str] | None = None) -> list[str]:
    """Danh sách cột đặc trưng của các nhóm được chọn (mặc định: mọi nhóm)."""
    return [column for name in (names or list(groups)) for column in groups[name]]


def usable_rows(frame: pd.DataFrame, features: list[str]) -> pd.Series:
    """Dòng dùng được để huấn luyện: đủ đặc trưng (qua giai đoạn khởi động) và đích là số đo gốc."""
    return frame[features].notna().all(axis=1) & ~frame["is_imputed"]


# %% Kiểm tra rò rỉ và đo đóng góp của từng nhóm


def check_no_leakage(data: pd.DataFrame, cfg: Config = CFG, min_lag: int = 24, seed: int = 0, t0: pd.Timestamp | None = None) -> bool:
    """Kiểm tra bằng thực nghiệm rằng đặc trưng không dùng thông tin tương lai.

    Chọn một gốc dự báo ``t0`` (mặc định: gốc ở giữa dữ liệu), làm nhiễu phụ tải từ thời
    điểm đầu tiên CHƯA được phép biết trở đi, rồi dựng lại đặc trưng. Mọi đặc trưng của
    các ngày có gốc không muộn hơn ``t0`` phải giữ nguyên. Nếu có cột nào đổi, cột đó đã
    nhìn vào tương lai.
    """
    rng = np.random.default_rng(seed)
    frame, groups = build_features(data, cfg, min_lag)
    features = all_features(groups)
    t0 = frame["origin"].iloc[len(frame) // 2] if t0 is None else t0
    first_unknown = t0 - pd.Timedelta(hours=min_lag - 24)
    noisy = data.copy()
    future = noisy.index >= first_unknown
    noisy.loc[future, "load"] = noisy.loc[future, "load"] + rng.normal(0, 5000, future.sum())
    frame_noisy, _ = build_features(noisy, cfg, min_lag)
    rows = frame["origin"] <= t0
    before, after = frame.loc[rows, features], frame_noisy.loc[rows, features]
    return bool(((before == after) | (before.isna() & after.isna())).all().all())


def ablate_groups(frame: pd.DataFrame, groups: dict[str, list[str]], data: pd.DataFrame, cfg: Config = CFG) -> pd.DataFrame:
    """Đo đóng góp của từng nhóm đặc trưng: thêm dần từng nhóm, huấn luyện trên train, chấm MAE trên validation.

    Dùng hai mô hình với tham số mặc định: Ridge (tuyến tính) và LightGBM (cây tăng
    cường), để thấy đặc trưng giúp từng loại mô hình bao nhiêu.
    """
    order = ["calendar", "holiday", "lag", "origin", "weather"]
    rows = []
    for k in range(1, len(order) + 1):
        features = all_features(groups, order[:k])
        usable = usable_rows(frame, features)
        train = frame[usable & (frame["split"] == "train")]
        val = frame[frame[features].notna().all(axis=1) & (frame["split"] == "val")]
        row = {"nhóm đặc trưng": " + ".join(order[:k]), "số đặc trưng": len(features)}
        models = {
            "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "LightGBM": LGBMRegressor(random_state=cfg.seed, n_jobs=cfg.n_jobs, verbose=-1),
        }
        for name, model in models.items():
            model.fit(train[features], train["y"])
            pred = forecast_frame(name, val.index, model.predict(val[features]), data, cfg)
            row[f"MAE {name} (MW)"] = score(pred)["MAE"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("nhóm đặc trưng")


if __name__ == "__main__":
    # %% [markdown]
    # ### 4.1 Dựng bảng đặc trưng
    #
    # Mỗi dòng là một giờ đích. Hai tuần đầu của dữ liệu không đủ lịch sử để tính các
    # đặc trưng trễ dài nhất (336 giờ) nên bị loại khỏi huấn luyện.

    # %%
    data = load_processed(CFG)
    frame, groups = build_features(data, CFG)
    features = all_features(groups)
    catalog = pd.DataFrame([{"nhóm": name, "số đặc trưng": len(cols), "các cột": ", ".join(cols)} for name, cols in groups.items()]).set_index("nhóm")
    with pd.option_context("display.max_colwidth", 200):
        show_table(catalog, f"Danh mục {len(features)} đặc trưng")
    usable = usable_rows(frame, features)
    counts = pd.DataFrame({"số giờ": frame.groupby("split").size(), "dùng được": usable.groupby(frame["split"]).sum()}).loc[["train", "val", "test"]]
    show_table(counts, "Số dòng theo tập")

    # %% [markdown]
    # ### 4.2 Kiểm tra rò rỉ dữ liệu
    #
    # Thử nghiệm: làm nhiễu phụ tải từ gốc dự báo trở đi rồi dựng lại đặc trưng. Nếu đặc
    # trưng của ngày đó không đổi thì chúng không nhìn vào tương lai. Phép thử thứ hai xác
    # nhận phép thử đủ nhạy: sửa giờ cuối cùng ĐÃ biết thì đặc trưng phải đổi.

    # %%
    print("Không rò rỉ (trễ tối thiểu 24 giờ):", check_no_leakage(data, CFG, min_lag=24))
    print("Không rò rỉ (trễ tối thiểu 48 giờ):", check_no_leakage(data, CFG, min_lag=48))

    # Lặp lại ở những gốc dự báo dễ sai nhất: hai ngày đổi giờ mùa hè/mùa đông (ngày địa
    # phương dài 23 và 25 giờ), ngày đầu năm, và ngày đầu tiên của validation và test.
    probes = ["2016-03-26 23:00", "2017-10-28 23:00", "2016-12-31 23:00", str(CFG.val_start)[:16], str(CFG.test_start)[:16]]
    passed = [check_no_leakage(data, CFG, min_lag=lag, t0=pd.Timestamp(text, tz="UTC")) for text in probes for lag in (24, 48)]
    print(f"Không rò rỉ ở {len(probes)} gốc dự báo đặc biệt (cả hai mức trễ): {all(passed)}")

    probe_origin = frame["origin"].iloc[len(frame) // 2]
    changed = data.copy()
    changed.loc[probe_origin - pd.Timedelta(hours=1), "load"] += 5000
    frame_changed, _ = build_features(changed, CFG)
    day = frame["origin"] == probe_origin
    print("Phép thử đủ nhạy (sửa giờ cuối đã biết thì đặc trưng đổi):", not frame.loc[day, features].equals(frame_changed.loc[day, features]))

    # %% [markdown]
    # ### 4.3 Đóng góp của từng nhóm đặc trưng
    #
    # Thêm dần từng nhóm và đo MAE trên validation (2018) với tham số mặc định. Mô hình
    # chỉ có lịch và ngày lễ không biết gì về mức phụ tải gần đây nên sai rất lớn; nhóm
    # trễ và nhóm thời tiết là hai bước nhảy chính.

    # %%
    ablation = ablate_groups(frame, groups, data, CFG)
    show_table(ablation, "MAE trên validation khi thêm dần từng nhóm đặc trưng", digits=0)
    save_table(ablation, "04_feature_ablation")

    # %%
    fig, ax = plt.subplots(figsize=(FIG_W, 2.9))
    steps = ["lịch", "+ ngày lễ", "+ trễ", "+ tại gốc", "+ thời tiết"]
    x = np.arange(len(steps))
    for offset, (column, color, label) in enumerate([("MAE Ridge (MW)", BLUE, "Ridge"), ("MAE LightGBM (MW)", ORANGE, "LightGBM")]):
        values = ablation[column].to_numpy()
        bars = ax.bar(x + (offset - 0.5) * 0.30, values, width=0.26, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.0f}" for v in values], padding=2, fontsize=7, color="#666666")
    ax.set_xticks(x, steps)
    ax.set_ylabel("MAE trên validation (MW)")
    ax.set_title("Mỗi nhóm đặc trưng thêm vào làm sai số giảm bao nhiêu")
    ax.grid(axis="x", visible=False)
    ax.legend()
    save_fig(fig, "04_feature_ablation")
