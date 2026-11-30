"""Bước 9 - Huấn luyện lần cuối và đánh giá trên tập test (năm 2019).

Đây là bước duy nhất dùng tập test. Mọi lựa chọn (đặc trưng, siêu tham số, số epoch,
chiến lược fine-tuning, thành phần của ensemble) đã được chốt ở các bước trước dựa
trên 2015-2018 và được đọc lại từ file, không quyết định gì thêm ở đây.

Mọi mô hình được huấn luyện lại trên cùng dữ liệu 2015-2018 rồi dự báo 365 ngày của
năm 2019, nên so sánh là công bằng.
"""

import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from src.backtest import MODEL_LABELS, forecast_frame, load_predictions, save_predictions
from src.baselines import holt_winters_forecast, naive_forecast
from src.config import CFG, Config
from src.data import load_processed
from src.dl import DL_MODELS, TrainConfig, daily_origins, make_dl_data, network_frame, predict_network, train_network, training_origins
from src.features import all_features, build_features, holiday_index, local_day
from src.metrics import bootstrap_mae_ci, daily_errors, dm_matrix, score, score_table
from src.ml import ML_MODELS, fit_predict
from src.plots import AQUA, BLUE, FIG_W, INK, INK_2, MUTED, ORANGE, date_axis, legend_below, load_json, local_naive, plt, save_fig, save_table, show_table
from src.transfer import TRANSFER_MODEL, fine_tune, load_sources, pool_sources

NETWORKS = [*DL_MODELS, TRANSFER_MODEL]  # mọi mạng nơ-ron: ba mạng của bước 6 và mạng fine-tuning của bước 7

# %% Huấn luyện lần cuối và dự báo tập test


def final_ml_frames(data: pd.DataFrame, tuning: dict, cfg: Config = CFG) -> list[pd.DataFrame]:
    """Huấn luyện từng mô hình Classic ML trên 2015-2018 với siêu tham số đã chốt, dự báo năm 2019."""
    frame, groups = build_features(data, cfg)
    features = all_features(groups)
    fit_rows, test_rows = frame["split"] != "test", frame["split"] == "test"
    frames = []
    for name in ML_MODELS:
        prediction, _ = fit_predict(name, tuning[name]["params"], frame, features, fit_rows, test_rows, cfg)
        frames.append(forecast_frame(name, frame.index[test_rows], prediction, data, cfg))
    return frames


def final_dl_frames(data: pd.DataFrame, training: dict, cfg: Config = CFG) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    """Huấn luyện lại từng mạng trên 2015-2018 rồi dự báo năm 2019.

    Không còn tập validation để early stopping, nên mỗi seed chạy lại đúng số epoch và
    đúng dãy learning rate đã ghi ở bước 6. Thống kê chuẩn hóa được tính lại trên
    2015-2018. Trả về ``(bảng trung bình các seed, bảng từng seed)``.
    """
    d = make_dl_data(data, cfg.test_start, cfg)
    train_origins = training_origins(d, cfg.test_start, cfg)
    test_origins = daily_origins(d, cfg.test_start, cfg.data_end, cfg)
    averaged, per_seed = [], []
    for name in DL_MODELS:
        tc = TrainConfig(**training[name]["config"])
        predictions = []
        for seed, run in training[name]["seeds"].items():
            model, _ = train_network(tc, d, train_origins, None, seed=int(seed), cfg=cfg, replay_lr=run["lr"])
            predictions.append(predict_network(model, d, test_origins, cfg))
            per_seed.append(network_frame(f"{name}_s{seed}", predictions[-1], d, test_origins, data, cfg))
        averaged.append(network_frame(name, np.mean(predictions, axis=0), d, test_origins, data, cfg))
    return averaged, per_seed


def final_transfer_frames(data: pd.DataFrame, transfer: dict, cfg: Config = CFG) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    """Lặp lại cả hai giai đoạn của mô hình fine-tuning với dữ liệu đến hết 2018, rồi dự báo năm 2019.

    Với mỗi seed: (1) huấn luyện trước trên các nước nguồn, lần này dùng dữ liệu của họ đến
    hết 2018, theo đúng số epoch và dãy learning rate đã ghi ở bước 7; (2) fine-tuning trên
    dữ liệu Pháp 2015-2018 theo chiến lược, số epoch và dãy learning rate đã ghi. Năm 2019
    của mọi nước đều không được dùng để huấn luyện.
    """
    tc = TrainConfig(**transfer["config"])
    pooled, pool_origins, _ = pool_sources(load_sources(cfg), cfg.test_start, cfg)
    d = make_dl_data(data, cfg.test_start, cfg)
    train_origins = training_origins(d, cfg.test_start, cfg)
    test_origins = daily_origins(d, cfg.test_start, cfg.data_end, cfg)
    predictions, per_seed = [], []
    for seed, run in transfer["seeds"].items():
        pretrained, _ = train_network(tc, pooled, pool_origins, None, seed=int(seed), cfg=cfg, replay_lr=run["pretrain_lr"])
        model, _ = fine_tune(tc, transfer["strategy"], transfer["lr_factor"], pretrained.state_dict(), d, train_origins, seed=int(seed), cfg=cfg, replay_lr=run["lr"])
        predictions.append(predict_network(model, d, test_origins, cfg))
        per_seed.append(network_frame(f"{TRANSFER_MODEL}_s{seed}", predictions[-1], d, test_origins, data, cfg))
    return [network_frame(TRANSFER_MODEL, np.mean(predictions, axis=0), d, test_origins, data, cfg)], per_seed


def ensemble_frame(frames: pd.DataFrame, members: list[str], data: pd.DataFrame, cfg: Config = CFG) -> pd.DataFrame:
    """Ensemble đơn giản: trung bình cộng dự báo của các mô hình thành viên."""
    wide = frames[frames["model"].isin(members)].pivot(index="time", columns="model", values="y_pred")
    return forecast_frame("ensemble", wide.index, wide[members].mean(axis=1), data, cfg)


# %% Phân tích sai số


def error_table(frames: pd.DataFrame, cfg: Config = CFG) -> pd.DataFrame:
    """Bảng sai số từng giờ kèm thông tin để phân nhóm: giờ địa phương, tháng, loại ngày."""
    table = frames[~frames["is_imputed"]].copy()
    times = pd.DatetimeIndex(table["time"])
    local = times.tz_convert(cfg.tz_local)
    day = local_day(times, cfg)
    is_holiday = day.isin(holiday_index(times, cfg))
    table["abs_error"] = (table["y_true"] - table["y_pred"]).abs()
    table["hour"] = local.hour
    table["month"] = local.month
    table["day_type"] = np.select([is_holiday, local.day_of_week == 5, local.day_of_week == 6], ["Ngày lễ", "Thứ Bảy", "Chủ nhật"], default="Ngày thường")
    return table


def worst_days(frames: pd.DataFrame, model: str, reference: str, data: pd.DataFrame, cfg: Config = CFG, top: int = 10) -> pd.DataFrame:
    """Những ngày mô hình ``model`` dự báo tệ nhất, kèm bối cảnh để tìm nguyên nhân."""
    daily = daily_errors(frames[frames["model"] == model])["mae"].sort_values(ascending=False).head(top)
    reference_daily = daily_errors(frames[frames["model"] == reference])["mae"]
    temp_daily = data["temp"].groupby(pd.Series(data.index - pd.Timedelta(hours=cfg.origin_hour_utc), index=data.index).dt.floor("D")).mean()
    holiday_days = holiday_index(data.index, cfg)
    rows = []
    for origin, value in daily.items():
        day = local_day(pd.DatetimeIndex([origin + pd.Timedelta(hours=12)]), cfg)[0]
        key = (origin - pd.Timedelta(hours=cfg.origin_hour_utc)).floor("D")
        rows.append(
            {
                "ngày": day.strftime("%Y-%m-%d"),
                "thứ": ["T2", "T3", "T4", "T5", "T6", "T7", "CN"][day.day_of_week],
                "ngày lễ": "có" if day in holiday_days else "",
                "sát ngày lễ": "có" if (day - pd.Timedelta(days=1) in holiday_days or day + pd.Timedelta(days=1) in holiday_days) else "",
                "MAE (MW)": value,
                f"MAE {reference} (MW)": reference_daily.get(origin, np.nan),
                "nhiệt độ TB (°C)": temp_daily.get(key, np.nan),
                "đổi so với hôm trước (°C)": temp_daily.get(key, np.nan) - temp_daily.get(key - pd.Timedelta(days=1), np.nan),
            }
        )
    return pd.DataFrame(rows).set_index("ngày")


def ablation_table(data: pd.DataFrame, tuning: dict, cfg: Config = CFG, models: tuple[str, ...] = ("ridge", "lgbm")) -> pd.DataFrame:
    """MAE trên test khi bỏ bớt một thành phần của pipeline, mỗi lần một thành phần."""
    frame, groups = build_features(data, cfg)
    frame48, groups48 = build_features(data, cfg, min_lag=48)
    no_weather = ["calendar", "holiday", "lag", "origin"]
    # Mỗi biến thể: (bảng đặc trưng, danh sách đặc trưng, cách chọn siêu tham số)
    variants = {
        "Đầy đủ (đã tinh chỉnh)": (frame, all_features(groups), "tuned"),
        "Siêu tham số mặc định, học thẳng mức phụ tải": (frame, all_features(groups), "default"),
        "Siêu tham số mặc định, học mức chênh": (frame, all_features(groups), "default_diff"),
        "Bỏ nhóm thời tiết": (frame, all_features(groups, no_weather), "tuned"),
        "Thông tin thận trọng (phụ tải trễ ít nhất 48 giờ)": (frame48, all_features(groups48), "tuned"),
        "Thận trọng và bỏ thời tiết": (frame48, all_features(groups48, no_weather), "tuned"),
    }
    rows = {}
    for label, (table, features, choice) in variants.items():
        fit_rows, test_rows = table["split"] != "test", table["split"] == "test"
        rows[label] = {}
        for name in models:
            params = {"tuned": tuning[name]["params"], "default": {}, "default_diff": {"target": "diff"}}[choice]
            prediction, _ = fit_predict(name, params, table, features, fit_rows, test_rows, cfg)
            rows[label][MODEL_LABELS[name]] = score(forecast_frame(name, table.index[test_rows], prediction, data, cfg))["MAE"]
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    # %% [markdown]
    # ### 9.1 Cấu hình đã chốt
    #
    # Thành phần của ensemble được chọn theo kết quả validation: mô hình Classic ML tốt
    # nhất và mạng nơ-ron tốt nhất của năm 2018.

    # %%
    data = load_processed(CFG)
    tuning, training, baseline = load_json("05_ml_tuning"), load_json("06_dl_training"), load_json("03_baseline_params")
    transfer = load_json("07_transfer_training")
    val_scores = pd.read_csv(CFG.results_dir / "07_all_val.csv", index_col=0)
    best_ml = val_scores.loc[ML_MODELS, "MAE"].idxmin()
    best_dl = val_scores.loc[NETWORKS, "MAE"].idxmin()
    members = [best_ml, best_dl]
    scale = baseline["mase_scale"]
    print(f"Classic ML tốt nhất trên validation: {MODEL_LABELS[best_ml]} ({val_scores.loc[best_ml, 'MAE']:.0f} MW)")
    print(f"Mạng nơ-ron tốt nhất trên validation: {MODEL_LABELS[best_dl]} ({val_scores.loc[best_dl, 'MAE']:.0f} MW)")
    val_ensemble = ensemble_frame(load_predictions("val", CFG, members), members, data)
    save_predictions(val_ensemble, "val")
    val_scores.loc["ensemble", "MAE"] = score(val_ensemble)["MAE"]
    print(f"Ensemble của hai mô hình này trên validation: {val_scores.loc['ensemble', 'MAE']:.0f} MW")

    # %% [markdown]
    # ### 9.2 Huấn luyện lần cuối trên 2015-2018 và dự báo năm 2019

    # %%
    test_times = data.index[data.index >= CFG.test_start]
    test_frames = [
        forecast_frame("naive_24h", test_times, naive_forecast(data["load"], test_times, 24), data),
        forecast_frame("naive_168h", test_times, naive_forecast(data["load"], test_times, 168), data),
        forecast_frame("holt_winters", test_times, holt_winters_forecast(data["load"], test_times, baseline["holt_winters"]), data),
        forecast_frame("tso", test_times, data.loc[test_times, "tso_forecast"], data),
    ]
    test_frames += final_ml_frames(data, tuning, CFG)
    dl_frames, dl_seed_frames = final_dl_frames(data, training, CFG)
    transfer_frames, transfer_seed_frames = final_transfer_frames(data, transfer, CFG)
    test_frames += dl_frames + transfer_frames
    dl_seed_frames += transfer_seed_frames
    test_predictions = pd.concat(test_frames, ignore_index=True)
    test_frames.append(ensemble_frame(test_predictions, members, data))
    test_predictions = pd.concat(test_frames, ignore_index=True)
    for frame in test_frames:
        save_predictions(frame, "test")
    for frame in dl_seed_frames:
        save_predictions(frame, "test", CFG, subdir="seeds")
    print(f"Đã dự báo {test_predictions['origin'].nunique()} ngày của năm 2019 bằng {test_predictions['model'].nunique()} mô hình")

    # %% [markdown]
    # ### 9.3 Kết quả chính
    #
    # Khoảng tin cậy 95% của MAE được tính bằng bootstrap theo khối 7 ngày. Với mạng nơ-ron,
    # dòng chính là dự báo trung bình của các seed; cột cuối cho biết từng lần huấn luyện
    # riêng lẻ dao động bao nhiêu.

    # %%
    test_scores = score_table(test_predictions, scale)
    intervals = {m: bootstrap_mae_ci(test_predictions[test_predictions["model"] == m], CFG.budget.n_boot, seed=CFG.seed) for m in test_scores.index}
    test_scores["MAE CI thấp"] = [intervals[m][0] for m in test_scores.index]
    test_scores["MAE CI cao"] = [intervals[m][1] for m in test_scores.index]
    seed_scores = pd.concat(dl_seed_frames).groupby("model").apply(lambda f: score(f)["MAE"])
    test_scores["MAE từng seed (TB ± ĐLC)"] = ""
    for name in NETWORKS:
        values = seed_scores[[i for i in seed_scores.index if i.startswith(f"{name}_s")]]
        test_scores.loc[name, "MAE từng seed (TB ± ĐLC)"] = f"{values.mean():.0f} ± {values.std(ddof=0):.0f}"
    test_scores["so với validation (%)"] = 100 * (test_scores["MAE"] / val_scores["MAE"].reindex(test_scores.index) - 1)
    show_table(test_scores.drop(columns="n_hours").rename(index=MODEL_LABELS), "Kết quả trên tập test (2019)")
    save_table(test_scores, "09_test_scores")

    # %%
    ordered = test_scores.sort_values("MAE", ascending=False)
    fig, ax = plt.subplots(figsize=(FIG_W, 3.6))
    y = np.arange(len(ordered))
    colors = [MUTED if m == "tso" else BLUE for m in ordered.index]
    ax.hlines(y, ordered["MAE CI thấp"], ordered["MAE CI cao"], color=colors, linewidth=1.6)
    ax.scatter(ordered["MAE"], y, s=34, color=colors, zorder=3, edgecolor="white", linewidth=1.2)
    for position, (name, row) in zip(y, ordered.iterrows()):
        ax.annotate(f"{row['MAE']:.0f}", (row["MAE CI cao"], position), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK_2)
    ax.set_yticks(y, [MODEL_LABELS[m] for m in ordered.index])
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([500, 700, 1000, 1500, 2000, 3000, 4000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("MAE trên test, thang log (MW); thanh ngang là khoảng tin cậy 95%")
    ax.set_title("Sai số của mọi mô hình trên năm 2019")
    ax.grid(axis="y", visible=False)
    save_fig(fig, "09_test_mae")

    # %% [markdown]
    # ### 9.4 Khác biệt có ý nghĩa thống kê không
    #
    # Kiểm định Diebold-Mariano trên MAE theo ngày, phương sai ước lượng kiểu Newey-West với
    # 7 độ trễ vì sai số của những ngày liền nhau có tương quan. Mỗi ô là p-value của giả
    # thuyết "hai mô hình sai như nhau"; p-value nhỏ nghĩa là khác biệt khó có thể do ngẫu nhiên.
    #
    # Bảng có nhiều cặp so sánh, nên ngưỡng 0,05 cho từng ô là lỏng. Với câu hỏi chính (mô hình
    # tốt nhất có hơn từng mô hình còn lại không), ô dưới áp thêm ngưỡng Bonferroni: 0,05 chia
    # cho số phép so sánh.

    # %%
    contenders = [m for m in test_scores.index if m not in ("naive_24h", "naive_168h")]
    p_values = dm_matrix(test_predictions, contenders)
    show_table(p_values.rename(index=MODEL_LABELS, columns=MODEL_LABELS), "p-value Diebold-Mariano (xếp theo MAE tăng dần)", digits=3)
    save_table(p_values, "09_dm_pvalues")
    best_model = contenders[0]
    strict = 0.05 / (len(contenders) - 1)
    print(f"Mô hình có MAE thấp nhất: {MODEL_LABELS[best_model]}. Khác biệt với từng mô hình còn lại (ngưỡng Bonferroni: {strict:.4f}):")
    for other in contenders[1:]:
        p = p_values.loc[best_model, other]
        verdict = "có ý nghĩa, kể cả theo ngưỡng Bonferroni" if p < strict else ("có ý nghĩa ở mức 5% nhưng KHÔNG qua ngưỡng Bonferroni" if p < 0.05 else "KHÔNG có ý nghĩa")
        print(f"  so với {MODEL_LABELS[other]:42s} p = {p:.2g} ({verdict})")

    # %% [markdown]
    # ### 9.5 Sai số tập trung ở đâu

    # %%
    shown = [best_ml, best_dl, "ensemble", "tso"]
    errors = error_table(test_predictions[test_predictions["model"].isin(shown)], CFG)
    by_hour = errors.pivot_table(index="hour", columns="model", values="abs_error", aggfunc="mean")[shown]
    fig, ax = plt.subplots(figsize=(FIG_W, 3.0))
    for name, color in zip(shown, (BLUE, ORANGE, AQUA, MUTED)):
        ax.plot(by_hour.index, by_hour[name], color=color, label=MODEL_LABELS[name])
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Giờ địa phương của giờ đích")
    ax.set_ylabel("MAE (MW)")
    ax.set_title("Sai số theo giờ trong ngày")
    legend_below(ax, ncol=2, y=-0.2)
    save_fig(fig, "09_error_by_hour")
    save_table(by_hour, "09_error_by_hour")

    # %%
    by_day_type = errors.pivot_table(index="day_type", columns="model", values="abs_error", aggfunc="mean")[shown].loc[["Ngày thường", "Thứ Bảy", "Chủ nhật", "Ngày lễ"]]
    by_day_type["số giờ"] = errors[errors["model"] == shown[0]].groupby("day_type").size()
    show_table(by_day_type.rename(columns=MODEL_LABELS), "MAE (MW) theo loại ngày", digits=0)
    by_month = errors.pivot_table(index="month", columns="model", values="abs_error", aggfunc="mean")[shown]
    show_table(by_month.rename(columns=MODEL_LABELS).T, "MAE (MW) theo tháng", digits=0)
    save_table(by_day_type, "09_error_by_day_type")
    save_table(by_month, "09_error_by_month")

    # %% [markdown]
    # Mười ngày dự báo tệ nhất của mô hình tốt nhất, kèm bối cảnh.

    # %%
    worst = worst_days(test_predictions, best_model, "tso", data, CFG)
    show_table(worst, f"Mười ngày tệ nhất của {MODEL_LABELS[best_model]}", digits=1)
    save_table(worst, "09_worst_days")

    # %%
    week = pd.date_range(pd.Timestamp("2019-01-20 23:00", tz="UTC"), periods=7 * 24, freq="h")
    by_time = test_predictions.pivot(index="time", columns="model", values="y_pred")
    fig, ax = plt.subplots(figsize=(FIG_W, 3.0))
    x = local_naive(week)
    ax.plot(x, data.loc[week, "load"] / 1000, color=INK, linewidth=1.8, label="Thực tế")
    ax.plot(x, by_time.loc[week, best_model] / 1000, color=BLUE, linewidth=1.2, label=MODEL_LABELS[best_model])
    ax.plot(x, by_time.loc[week, "tso"] / 1000, color=MUTED, linewidth=1.2, label=MODEL_LABELS["tso"])
    ax.set_ylabel("Phụ tải (GW)")
    ax.set_title("Một tuần mùa đông trong tập test (21-27/01/2019)")
    date_axis(ax)
    legend_below(ax, ncol=3)
    save_fig(fig, "09_test_week")

    # %% [markdown]
    # ### 9.6 Bỏ bớt từng thành phần thì mất bao nhiêu
    #
    # Mỗi dòng bỏ hoặc thay đúng một thành phần của pipeline. Hai dòng "thận trọng" mô
    # phỏng điều kiện gần vận hành thật hơn: số đo phụ tải của ngày liền trước chưa có, và
    # không có thời tiết của ngày đích. Với Ridge, "học mức chênh" không áp dụng (mô hình
    # tuyến tính đã tự làm được việc đó) nên hai dòng siêu tham số mặc định giống nhau.
    #
    # Các dòng bỏ thời tiết hoặc dùng thông tin thận trọng giữ nguyên siêu tham số đã tinh
    # chỉnh cho bộ đặc trưng đầy đủ, không tinh chỉnh lại cho từng biến thể. Mức tăng sai số
    # ở các dòng đó vì thế có thể hơi lớn hơn so với khi mỗi biến thể được tinh chỉnh riêng.

    # %%
    ablation = ablation_table(data, tuning, CFG)
    ablation_change = 100 * (ablation / ablation.iloc[0] - 1)
    show_table(ablation, "MAE trên test (MW)", digits=0)
    show_table(ablation_change, "Thay đổi so với pipeline đầy đủ (%)", digits=1)
    save_table(ablation, "09_ablation")

    # %% [markdown]
    # Bảng này là lời cảnh báo quan trọng nhất của bài. Sai số thấp ở mục 9.3 dựa trên hai
    # điều kiện thuận lợi: có nhiệt độ thực đo của ngày đích, và có số đo phụ tải đến sát thời
    # điểm ra dự báo. Bỏ một trong hai, sai số tăng khoảng 33-44%. Bỏ cả hai, sai số tăng lên
    # hơn gấp đôi và cao hơn hẳn dự báo của đơn vị vận hành. Vì vậy **không thể kết luận các mô
    # hình ở đây tốt hơn dự báo vận hành trong điều kiện làm việc thật.**
    #
    # Một chi tiết nhỏ ở hai dòng đầu: Ridge với tham số mặc định (716 MW) còn nhỉnh hơn Ridge
    # đã tinh chỉnh (724 MW). Khi tinh chỉnh chỉ cải thiện dưới 1% trên cross-validation thì
    # phần cải thiện đó không bảo đảm giữ được trên một năm khác.

    # %% [markdown]
    # ### 9.7 Tóm tắt

    # %%
    reference = test_scores.loc["tso", "MAE"]
    naive = test_scores.loc["naive_24h", "MAE"]
    summary = pd.DataFrame(
        {
            "MAE (MW)": test_scores["MAE"],
            "MAPE (%)": test_scores["MAPE"],
            "giảm so với naive 24 giờ (%)": 100 * (1 - test_scores["MAE"] / naive),
            "so với dự báo vận hành (%)": 100 * (test_scores["MAE"] / reference - 1),
        }
    )
    show_table(summary.rename(index=MODEL_LABELS), "Tổng kết trên tập test")
    save_table(summary, "09_summary")

    # %% [markdown]
    # ### 9.8 Kết luận
    #
    # 1. **Mô hình tốt nhất là ensemble**, tức trung bình cộng dự báo của XGBoost và GRU
    #    fine-tuning: MAE khoảng 520 MW, MAPE dưới 1%, thấp hơn naive "cùng giờ hôm qua" 83%.
    #    Khác biệt với GRU fine-tuning đứng riêng (549 MW) có ý nghĩa ở mức 5% nhưng không qua
    #    ngưỡng Bonferroni; với mọi mô hình còn lại thì khác biệt rất rõ.
    # 2. **Fine-tuning là cải thiện lớn nhất trong các mạng nơ-ron.** GRU huấn luyện trước trên
    #    8 nước rồi tinh chỉnh cho Pháp đạt 549 MW, so với 611 MW của GRU huấn luyện từ đầu;
    #    tính từng lần chạy riêng lẻ là 565 ± 3 so với 631 ± 31 MW. Một phần khoảng cách đến từ
    #    việc GRU huấn luyện từ đầu chưa hội tụ ổn định trong ngân sách 50 epoch (mục 6.4 và 7.4).
    # 3. **Nhóm kế tiếp ngang tầm nhau.** GRU huấn luyện từ đầu, XGBoost, MLP và LightGBM nằm
    #    trong khoảng 611-631 MW và không khác nhau có ý nghĩa thống kê: Deep Learning và cây
    #    tăng cường cho độ chính xác tương đương trên bài toán này.
    # 4. **Feature engineering và cách đặt bài toán quyết định phần lớn kết quả.** Với cùng
    #    LightGBM trên test: tham số mặc định 980 MW; cho mô hình học mức chênh so với hôm qua
    #    704 MW; tinh chỉnh thêm 631 MW; bỏ nhóm thời tiết thì quay lại 908 MW. Ridge theo từng
    #    giờ, một mô hình tuyến tính, đã có sai số thấp hơn dự báo của đơn vị vận hành nhờ bộ
    #    đặc trưng.
    # 5. **Sai số trên test xấp xỉ sai số trên validation** (ensemble 522 so với 516 MW; chênh
    #    không quá 7% với mọi mô hình học máy), nên không có dấu hiệu việc chọn mô hình quá
    #    khớp với năm 2018.
    # 6. **Sai số tập trung vào mùa đông và cuối năm.** Bốn trong mười ngày sai nhiều nhất nằm
    #    trong khoảng 23-31/12; phần lớn số còn lại là ngày mùa đông. Tháng 12 cũng là tháng
    #    có sai số cao nhất, gấp gần ba lần tháng 9.
    # 7. **Giới hạn.** Kết quả dùng thời tiết thực đo và số đo phụ tải đến sát giờ ra dự báo
    #    (mục 9.6). Dự báo của đơn vị vận hành không có hai điều kiện đó nên chỉ là mốc tham
    #    chiếu, không phải đối thủ ngang hàng. Ngoài ra, tập test đã được xem một lần với một
    #    phiên bản trước của pipeline (ensemble khi đó đạt 567 MW); những thay đổi sau đó (năm
    #    đặc trưng mới, không gian tìm kiếm, fine-tuning) đều được chọn bằng validation và
    #    cross-validation, nhưng con số trên test vì thế không còn là lần nhìn đầu tiên.
