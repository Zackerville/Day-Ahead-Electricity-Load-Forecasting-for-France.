"""Bước 2 - Khám phá dữ liệu (EDA).

Mục đích: hiểu phụ tải thay đổi theo những quy luật nào, để mỗi đặc trưng ở bước 4
đều có căn cứ từ dữ liệu. Chỉ dùng giai đoạn 2015-2018; năm 2019 là tập test nên
không được nhìn tới, kể cả để vẽ hình.
"""

import holidays
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import MSTL
from statsmodels.tsa.stattools import acf, pacf

from src.config import CFG, Config
from src.data import load_processed
from src.plots import AQUA, BLUE, CMAP_SEQ, FIG_W, INK, INK_2, ORANGE, legend_below, plt, save_fig, save_table, show_table

# %% Chuẩn bị bảng phân tích

DAY_TYPES = ["Ngày thường", "Thứ Bảy", "Chủ nhật", "Ngày lễ"]
SEASONS = {12: "Đông", 1: "Đông", 2: "Đông", 3: "Xuân", 4: "Xuân", 5: "Xuân", 6: "Hè", 7: "Hè", 8: "Hè", 9: "Thu", 10: "Thu", 11: "Thu"}


def eda_frame(data: pd.DataFrame, cfg: Config = CFG) -> pd.DataFrame:
    """Bảng phân tích theo giờ địa phương của giai đoạn 2015-2018, kèm loại ngày và mùa."""
    e = data[data.index < cfg.test_start].copy()
    local = e.index.tz_convert(cfg.tz_local)
    day = local.tz_localize(None).normalize()
    is_holiday = day.isin(pd.DatetimeIndex(sorted(holidays.country_holidays(cfg.country, years=range(2014, 2020)).keys())))
    e["load_gw"] = e["load"] / 1000
    e["day"] = day
    e["hour"] = local.hour
    e["dow"] = local.day_of_week
    e["month"] = local.month
    e["season"] = e["month"].map(SEASONS)
    e["day_type"] = np.select([is_holiday, e["dow"] == 5, e["dow"] == 6], ["Ngày lễ", "Thứ Bảy", "Chủ nhật"], default="Ngày thường")
    return e


def daily_means(e: pd.DataFrame) -> pd.DataFrame:
    """Trung bình theo ngày của phụ tải và nhiệt độ, kèm loại ngày."""
    return e.groupby("day").agg(load_gw=("load_gw", "mean"), temp=("temp", "mean"), day_type=("day_type", "first"), season=("season", "first"))


def heating_slope(daily: pd.DataFrame, base: float) -> float:
    """Độ nhạy nhiệt của phụ tải (GW cho mỗi °C lạnh thêm), ước lượng trên các ngày thường lạnh hơn ``base``."""
    cold = daily[(daily["day_type"] == "Ngày thường") & (daily["temp"] < base)]
    slope, _ = np.polyfit(cold["temp"], cold["load_gw"], 1)
    return float(-slope)


# %% Các hình


def plot_overview(daily: pd.DataFrame) -> None:
    """Phụ tải và nhiệt độ trung bình ngày: hai khung dùng chung trục thời gian."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(FIG_W, 4.2), sharex=True, height_ratios=[1.3, 1])
    top.plot(daily.index, daily["load_gw"], color=BLUE, linewidth=0.9)
    top.set_ylabel("Phụ tải (GW)")
    top.set_title("Phụ tải mùa đông cao hơn mùa hè khoảng 1,5 lần và ngược pha với nhiệt độ")
    bottom.plot(daily.index, daily["temp"], color=ORANGE, linewidth=0.9)
    bottom.set_ylabel("Nhiệt độ (°C)")
    save_fig(fig, "02_overview")


def plot_daily_profiles(e: pd.DataFrame) -> None:
    """Hình dạng phụ tải trong ngày theo loại ngày, mùa đông và mùa hè."""
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.0), sharey=True)
    colors = {"Ngày thường": BLUE, "Thứ Bảy": ORANGE, "Chủ nhật": AQUA}
    for ax, season in zip(axes, ("Đông", "Hè")):
        part = e[e["season"] == season]
        for day_type, color in colors.items():
            profile = part[part["day_type"] == day_type].groupby("hour")["load_gw"].mean()
            ax.plot(profile.index, profile.values, color=color, label=day_type)
        ax.set_title(f"Mùa {season.lower()}")
        ax.set_xlabel("Giờ địa phương")
        ax.set_xticks(range(0, 24, 4))
    axes[0].set_ylabel("Phụ tải trung bình (GW)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    save_fig(fig, "02_daily_profiles")


def plot_week_heatmap(e: pd.DataFrame) -> None:
    """Phụ tải trung bình theo giờ trong ngày và thứ trong tuần."""
    table = e.pivot_table(index="dow", columns="hour", values="load_gw", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(FIG_W, 2.5))
    image = ax.imshow(table.to_numpy(), aspect="auto", cmap=CMAP_SEQ)
    ax.set_yticks(range(7), ["T2", "T3", "T4", "T5", "T6", "T7", "CN"])
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Giờ địa phương")
    ax.set_title("Chu kỳ tuần: cuối tuần thấp hơn, rõ nhất vào ban ngày")
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="Phụ tải trung bình (GW)", pad=0.02)
    save_fig(fig, "02_week_heatmap")


def plot_temperature(daily: pd.DataFrame, cfg: Config = CFG) -> None:
    """Quan hệ phụ tải - nhiệt độ theo ngày (chỉ ngày thường, để loại ảnh hưởng của loại ngày)."""
    work = daily[daily["day_type"] == "Ngày thường"]
    bins = work.groupby(work["temp"].round())["load_gw"].median()
    fig, ax = plt.subplots(figsize=(FIG_W, 3.2))
    ax.scatter(work["temp"], work["load_gw"], s=9, color=BLUE, alpha=0.35, linewidths=0)
    ax.plot(bins.index, bins.values, color=INK, linewidth=1.6)
    for base, label in ((cfg.hdd_base, "ngưỡng sưởi"), (cfg.cdd_base, "ngưỡng làm mát")):
        ax.axvline(base, color=INK_2, linewidth=0.8)
        ax.annotate(f"{label}\n{base:g} °C", (base, ax.get_ylim()[1]), xytext=(4, -4), textcoords="offset points", va="top", fontsize=7.5, color=INK_2)
    ax.set_xlabel("Nhiệt độ trung bình ngày (°C)")
    ax.set_ylabel("Phụ tải trung bình ngày (GW)")
    ax.set_title("Dưới 15 °C, mỗi độ lạnh thêm làm phụ tải tăng gần như tuyến tính")
    save_fig(fig, "02_temperature")


def plot_autocorrelation(load: pd.Series) -> None:
    """Tự tương quan (ACF) và tự tương quan riêng phần (PACF) của phụ tải theo giờ."""
    acf_values = acf(load, nlags=336, fft=True)
    pacf_values = pacf(load, nlags=200, method="ywm")
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(FIG_W, 4.2))
    top.plot(range(len(acf_values)), acf_values, color=BLUE)
    top.set_title("ACF: đỉnh lặp lại mỗi 24 giờ; đỉnh ở 168 giờ (một tuần) nhô cao hơn các đỉnh lân cận")
    top.set_xticks(range(0, 337, 24))
    top.set_ylabel("Tự tương quan")
    bottom.vlines(range(1, len(pacf_values)), 0, pacf_values[1:], color=BLUE, linewidth=1.0)
    bottom.set_title("PACF: ngoài vài giờ gần nhất, các độ trễ quanh 24 và 168 giờ vẫn mang thông tin riêng")
    bottom.set_xticks(range(0, 201, 24))
    bottom.set_xlabel("Độ trễ (giờ)")
    bottom.set_ylabel("Tự tương quan riêng phần")
    bottom.set_ylim(-0.6, 0.6)
    fig.tight_layout()
    save_fig(fig, "02_autocorrelation")


def plot_decomposition(e: pd.DataFrame, start: str = "2018-01-08", weeks: int = 6) -> None:
    """Phân rã MSTL một đoạn 6 tuần thành xu hướng, mùa ngày, mùa tuần và phần dư."""
    first = pd.Timestamp(start, tz="UTC")
    part = e.loc[first : first + pd.Timedelta(weeks=weeks) - pd.Timedelta(hours=1), "load_gw"]
    result = MSTL(part.to_numpy(), periods=(24, 168)).fit()
    x = part.index.tz_convert(CFG.tz_local).tz_localize(None)
    panels = [
        ("Quan sát", part.to_numpy()),
        ("Xu hướng", result.trend),
        ("Mùa ngày (24 giờ)", result.seasonal[:, 0]),
        ("Mùa tuần (168 giờ)", result.seasonal[:, 1]),
        ("Phần dư", result.resid),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(FIG_W, 6.2), sharex=True)
    for ax, (title, values) in zip(axes, panels):
        ax.plot(x, values, color=BLUE, linewidth=0.9)
        ax.set_ylabel("GW")
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    save_fig(fig, "02_decomposition")


if __name__ == "__main__":
    # %% [markdown]
    # ### 2.1 Bức tranh chung
    #
    # Phụ tải Pháp có tính mùa năm rất mạnh và ngược pha với nhiệt độ, vì một phần lớn
    # nhà ở sưởi bằng điện.

    # %%
    data = load_processed(CFG)
    e = eda_frame(data, CFG)
    daily = daily_means(e)
    summary = e.groupby(e["day"].dt.year.rename("năm"))["load_gw"].agg(["mean", "min", "max"]).rename(columns={"mean": "trung bình", "min": "thấp nhất", "max": "cao nhất"})
    show_table(summary, "Phụ tải theo năm (GW)", digits=1)
    plot_overview(daily)

    # %% [markdown]
    # ### 2.2 Chu kỳ ngày và chu kỳ tuần
    #
    # Trong ngày có hai đỉnh (sáng và tối); mùa đông đỉnh tối cao hơn hẳn. Thứ Bảy và Chủ nhật
    # thấp hơn ngày thường và đỉnh sáng đến muộn hơn. Suy ra đặc trưng: giờ, thứ, cờ cuối tuần.

    # %%
    plot_daily_profiles(e)
    plot_week_heatmap(e)

    # %% [markdown]
    # ### 2.3 Ngày lễ
    #
    # Ngày lễ rơi vào giữa tuần có phụ tải gần với Chủ nhật hơn là ngày thường. Suy ra đặc
    # trưng: cờ ngày lễ, và cờ cho biết ngày được dùng làm tham chiếu (hôm qua, tuần trước)
    # có phải ngày nghỉ không.

    # %%
    by_type = daily.groupby(["season", "day_type"])["load_gw"].mean().unstack()[DAY_TYPES].loc[["Đông", "Xuân", "Hè", "Thu"]]
    show_table(by_type, "Phụ tải trung bình ngày theo mùa và loại ngày (GW)", digits=1)
    save_table(by_type, "02_load_by_day_type")

    # %% [markdown]
    # ### 2.4 Nhiệt độ
    #
    # Quan hệ phụ tải - nhiệt độ có dạng gấp khúc: dốc mạnh khi lạnh, gần phẳng ở khoảng
    # 15-20 °C, nhích lên khi nóng. Suy ra đặc trưng: độ-ngày sưởi `max(0, 15 - T)` và độ-ngày
    # làm mát `max(0, T - 20)`, thay vì đưa nhiệt độ thô vào mô hình tuyến tính.

    # %%
    plot_temperature(daily, CFG)
    slope = heating_slope(daily, CFG.hdd_base)
    corr = daily.groupby("season")[["load_gw", "temp"]].corr().xs("temp", level=1)["load_gw"].loc[["Đông", "Xuân", "Hè", "Thu"]]
    print(f"Độ nhạy nhiệt mùa lạnh: khoảng {slope:.2f} GW cho mỗi °C lạnh thêm (ngày thường, dưới {CFG.hdd_base:g} °C)")
    show_table(corr.rename("tương quan phụ tải - nhiệt độ").to_frame().T, "Theo mùa")

    # %% [markdown]
    # ### 2.5 Tự tương quan
    #
    # Phụ tải giờ này giống nhất với chính nó 24 giờ và 168 giờ trước. Suy ra đặc trưng trễ
    # cùng giờ: 24, 48, 72, 168, 336 giờ.

    # %%
    plot_autocorrelation(e["load"])
    values = acf(e["load"], nlags=336, fft=True)
    show_table(pd.DataFrame({"độ trễ (giờ)": [1, 24, 48, 168, 336], "ACF": [values[k] for k in (1, 24, 48, 168, 336)]}).set_index("độ trễ (giờ)").T, digits=3)

    # %% [markdown]
    # ### 2.6 Phân rã chuỗi
    #
    # Tách sáu tuần đầu năm 2018 thành các thành phần: xu hướng (chủ yếu do nhiệt độ), mùa
    # ngày, mùa tuần và phần dư. Hai thành phần mùa có biên độ cùng cỡ, nên mô hình cần cả hai.

    # %%
    plot_decomposition(e)

    # %% [markdown]
    # ### 2.7 Từ nhận định đến đặc trưng
    #
    # | Nhận định từ dữ liệu | Đặc trưng ở bước 4 |
    # |---|---|
    # | Hai đỉnh trong ngày, hình dạng đổi theo mùa | giờ, ngày trong năm (kèm sin/cos) |
    # | Cuối tuần thấp hơn ngày thường | thứ, cờ cuối tuần |
    # | Ngày lễ giống Chủ nhật | cờ ngày lễ, ngày trước và sau lễ, ngày bắc cầu |
    # | ACF đạt đỉnh ở 24 và 168 giờ | phụ tải cùng giờ 24, 48, 72, 168, 336 giờ trước |
    # | Mức phụ tải trôi chậm theo thời tiết | thống kê 24 giờ và 7 ngày gần nhất tại gốc dự báo |
    # | Quan hệ gấp khúc với nhiệt độ | độ-ngày sưởi và làm mát |
    # | Tòa nhà nóng lên, nguội đi chậm | nhiệt độ làm trơn, trung bình 24 giờ |
