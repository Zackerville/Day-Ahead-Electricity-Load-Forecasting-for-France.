"""Bước 3 - Mô hình mốc: mức tối thiểu mà mọi mô hình phức tạp hơn phải vượt.

- **Naive theo mùa**: lấy đúng giá trị cùng giờ hôm qua (24 giờ trước) hoặc tuần trước (168 giờ trước).
- **Holt-Winters hai mùa**: san bằng mũ với hai chu kỳ ngày và tuần, phương pháp
  thống kê cổ điển dành riêng cho phụ tải điện.
- **Dự báo của đơn vị vận hành lưới**: dự báo ngày-tới chính thức công bố trên
  ENTSO-E. Đây là mốc tham chiếu, không phải đối thủ ngang hàng, vì nó được lập sớm
  hơn và dùng dự báo thời tiết chứ không phải thời tiết thực đo.
"""

import itertools

import numpy as np
import pandas as pd

from src.backtest import MODEL_LABELS, forecast_frame, origin_of, save_predictions, split_of
from src.config import CFG, Config
from src.data import load_processed
from src.metrics import mae, naive_scale, score_table
from src.plots import AQUA, BLUE, FIG_W, INK, ORANGE, date_axis, legend_below, local_naive, plt, save_fig, save_json, save_table, show_table

# %% Naive theo mùa


def naive_forecast(load: pd.Series, times: pd.DatetimeIndex, period: int) -> np.ndarray:
    """Dự báo naive theo mùa: giá trị của ``period`` giờ trước giờ đích."""
    return load.shift(period).reindex(times).to_numpy()


# %% Holt-Winters hai mùa


def double_seasonal_filter(y: np.ndarray, alpha: float, delta: float, omega: float, day: int = 24, week: int = 168):
    """Bộ lọc san bằng mũ hai mùa (dạng cộng, không có xu hướng).

    Tại mỗi giờ ``t`` cập nhật ba thành phần::

        mức        L[t] = alpha * (y[t] - D[t-24] - W[t-168]) + (1 - alpha) * L[t-1]
        mùa ngày   D[t] = delta * (y[t] - L[t]    - W[t-168]) + (1 - delta) * D[t-24]
        mùa tuần   W[t] = omega * (y[t] - L[t]    - D[t])     + (1 - omega) * W[t-168]

    Ba hệ số nằm trong (0, 1): càng lớn thì thành phần tương ứng càng bám nhanh số đo
    mới. Giá trị tại ``t`` chỉ phụ thuộc số đo đến ``t`` nên bộ lọc không dùng tương lai.
    """
    n = len(y)
    y = list(map(float, y))
    level, daily, weekly = [0.0] * n, [0.0] * n, [0.0] * n
    start = sum(y[:week]) / week
    for t in range(week):  # khởi tạo bằng tuần đầu tiên
        level[t] = start
        weekly[t] = y[t] - start
    for t in range(week, n):
        d_prev, w_prev = daily[t - day], weekly[t - week]
        level[t] = alpha * (y[t] - d_prev - w_prev) + (1 - alpha) * level[t - 1]
        daily[t] = delta * (y[t] - level[t] - w_prev) + (1 - delta) * d_prev
        weekly[t] = omega * (y[t] - level[t] - daily[t]) + (1 - omega) * w_prev
    return np.array(level), np.array(daily), np.array(weekly)


def holt_winters_forecast(load: pd.Series, times: pd.DatetimeIndex, params: dict, cfg: Config = CFG, day: int = 24, week: int = 168) -> np.ndarray:
    """Dự báo ngày-tới bằng Holt-Winters hai mùa cho các giờ đích ``times``.

    Với giờ đích cách giờ cuối cùng đã biết ``a`` đúng ``k`` giờ (``k = 1..24``)::

        dự báo = L[a] + D[a + k - 24] + W[a + k - 168]

    tức mức hiện tại cộng hai thành phần mùa mới nhất của đúng vị trí đó trong chu kỳ.
    """
    level, daily, weekly = double_seasonal_filter(load.to_numpy(dtype=float), **params, day=day, week=week)
    position = pd.Series(np.arange(len(load)), index=load.index)
    target = position.reindex(times).to_numpy()
    last = position.reindex(origin_of(times, cfg.origin_hour_utc)).to_numpy() - 1
    valid = last >= 2 * week  # cần ít nhất hai tuần để các thành phần mùa ổn định
    a = np.where(valid, last, 2 * week).astype(int)
    k = (target - a).astype(int)
    forecast = level[a] + daily[a + k - day] + weekly[a + k - week]
    return np.where(valid, forecast, np.nan)


def tune_holt_winters(load: pd.Series, times: pd.DatetimeIndex, cfg: Config = CFG) -> tuple[dict, pd.DataFrame]:
    """Chọn ba hệ số san bằng bằng tìm kiếm lưới, tối thiểu hóa MAE dự báo ngày-tới trên ``times``.

    Tiêu chí là sai số của ĐÚNG bài toán (dự báo 24 giờ tới) chứ không phải sai số một
    bước như cách ước lượng mặc định của các thư viện.
    """
    y_true = load.reindex(times).to_numpy()
    rows = []
    for alpha, delta, omega in itertools.product((0.05, 0.1, 0.2, 0.4, 0.7), (0.05, 0.15, 0.3, 0.5), (0.05, 0.15, 0.3, 0.5)):
        params = {"alpha": alpha, "delta": delta, "omega": omega}
        forecast = holt_winters_forecast(load, times, params, cfg)
        ok = ~np.isnan(forecast)
        rows.append({**params, "MAE": mae(y_true[ok], forecast[ok])})
    grid = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    best = grid.iloc[0][["alpha", "delta", "omega"]].to_dict()
    return best, grid


if __name__ == "__main__":
    # %% [markdown]
    # ### 3.1 Thang đo và hai mô hình naive
    #
    # MASE chia MAE của mô hình cho MAE của dự báo naive "cùng giờ hôm qua" trên tập train,
    # nên MASE < 1 nghĩa là tốt hơn naive.

    # %%
    data = load_processed(CFG)
    load, times = data["load"], data.index
    split = split_of(times, CFG)
    train_times, val_times = times[split == "train"], times[split == "val"]
    scale = naive_scale(load[train_times].mask(data.loc[train_times, "is_imputed"]), CFG.naive_period)
    print(f"Thang đo MASE (MAE của naive 24 giờ trên train): {scale:.0f} MW")

    val_frames = [
        forecast_frame("naive_24h", val_times, naive_forecast(load, val_times, 24), data),
        forecast_frame("naive_168h", val_times, naive_forecast(load, val_times, 168), data),
    ]

    # %% [markdown]
    # ### 3.2 Holt-Winters hai mùa
    #
    # Ba hệ số san bằng được chọn trên tập train (2015-2017) rồi giữ nguyên khi dự báo năm 2018.

    # %%
    hw_params, hw_grid = tune_holt_winters(load[train_times], train_times, CFG)
    show_table(hw_grid.head(5), "Năm bộ hệ số tốt nhất trên train", digits=3)
    val_frames.append(forecast_frame("holt_winters", val_times, holt_winters_forecast(load, val_times, hw_params), data))
    save_json({"holt_winters": hw_params, "mase_scale": scale}, "03_baseline_params")

    # %% [markdown]
    # ### 3.3 Dự báo của đơn vị vận hành lưới và bảng so sánh

    # %%
    val_frames.append(forecast_frame("tso", val_times, data.loc[val_times, "tso_forecast"], data))
    val_predictions = pd.concat(val_frames, ignore_index=True)
    for frame in val_frames:
        save_predictions(frame, "val")
    baseline_scores = score_table(val_predictions, scale)
    show_table(baseline_scores.rename(index=MODEL_LABELS), "Mô hình mốc trên validation (2018)")
    save_table(baseline_scores, "03_baselines_val")

    # %% [markdown]
    # Một tuần có đợt rét cuối tháng 2/2018 cho thấy vì sao naive thất bại: khi nhiệt độ
    # tụt nhanh, phụ tải hôm nay khác hẳn hôm qua và tuần trước.

    # %%
    week_start = pd.Timestamp("2018-02-24 23:00", tz="UTC")
    week = pd.date_range(week_start, periods=7 * 24, freq="h")
    fig, ax = plt.subplots(figsize=(FIG_W, 3.0))
    x = local_naive(week)
    ax.plot(x, data.loc[week, "load"] / 1000, color=INK, linewidth=1.8, label="Thực tế")
    for name, color in (("naive_24h", BLUE), ("holt_winters", ORANGE), ("tso", AQUA)):
        series = val_predictions[val_predictions["model"] == name].set_index("time")["y_pred"]
        ax.plot(x, series.reindex(week) / 1000, color=color, linewidth=1.2, label=MODEL_LABELS[name])
    ax.set_ylabel("Phụ tải (GW)")
    ax.set_title("Đợt rét cuối tháng 2/2018: mô hình mốc bám theo chậm một ngày")
    date_axis(ax)
    legend_below(ax, ncol=2)
    save_fig(fig, "03_baselines_week")
