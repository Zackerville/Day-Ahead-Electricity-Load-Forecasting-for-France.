"""Trang demo: chọn dữ liệu, đặc trưng, mô hình và cấu hình; huấn luyện; đánh giá; xem kết quả.

Chạy từ thư mục gốc của dự án::

    streamlit run app.py

Trang này dùng lại đúng các hàm trong ``src/`` (dựng đặc trưng, huấn luyện, chấm điểm), nên
con số nó cho ra được tính theo cùng cách với pipeline. Nó cần file dữ liệu đã làm sạch
của bước 1 (``python main.py --step data``).
"""

import time

import numpy as np
import pandas as pd
import streamlit as st

from src.backtest import forecast_frame
from src.baselines import naive_forecast
from src.config import CFG
from src.data import load_processed
from src.features import all_features, build_features
from src.metrics import naive_scale, score
from src.ml import fit_predict
from src.plots import BLUE, FIG_W, INK, MUTED, date_axis, legend_below, local_naive, plt

MODELS = {"ridge": "Ridge", "rf": "Random Forest", "xgb": "XGBoost", "lgbm": "LightGBM", "mlp": "MLP (mạng nơ-ron)", "gru": "GRU (mạng nơ-ron)"}
NETWORKS = ("mlp", "gru")
GROUPS = {"calendar": "Lịch", "holiday": "Ngày lễ", "lag": "Phụ tải trễ", "origin": "Thống kê tại gốc dự báo", "weather": "Thời tiết"}
EVAL_SETS = {"val": "Validation 2018 (huấn luyện đến hết 2017)", "test": "Test 2019 (huấn luyện đến hết 2018)"}


# ----- Dữ liệu và đặc trưng (được nhớ lại giữa các lần bấm nút) -----


@st.cache_data(show_spinner="Đang đọc dữ liệu ...")
def get_data() -> pd.DataFrame:
    return load_processed(CFG)


@st.cache_data(show_spinner="Đang dựng đặc trưng ...")
def get_features(min_lag: int) -> tuple[pd.DataFrame, dict]:
    return build_features(get_data(), CFG, min_lag)


def periods(eval_set: str, start_year: int) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Trả về ``(đầu giai đoạn huấn luyện, cuối giai đoạn huấn luyện = đầu giai đoạn đánh giá, cuối giai đoạn đánh giá)``."""
    fit_start = max(CFG.data_start, pd.Timestamp(f"{start_year - 1}-12-31 23:00", tz="UTC"))
    if eval_set == "val":
        return fit_start, CFG.val_start, CFG.test_start
    return fit_start, CFG.test_start, CFG.data_end


# ----- Huấn luyện và dự báo -----


def run_classic(name: str, params: dict, group_names: list[str], min_lag: int, eval_set: str, start_year: int) -> dict:
    """Huấn luyện một mô hình Classic ML trên giai đoạn đã chọn rồi dự báo giai đoạn đánh giá."""
    data = get_data()
    frame, groups = get_features(min_lag)
    features = all_features(groups, group_names)
    fit_start, fit_end, eval_end = periods(eval_set, start_year)
    fit_rows = (frame.index >= fit_start) & (frame.index < fit_end)
    eval_rows = (frame.index >= fit_end) & (frame.index < eval_end)
    started = time.perf_counter()
    prediction, _ = fit_predict(name, params, frame, features, fit_rows, eval_rows, CFG)
    return {
        "frame": forecast_frame(name, frame.index[eval_rows], prediction, data, CFG),
        "seconds": time.perf_counter() - started,
        "n_train": int(fit_rows.sum()),
        "n_features": len(features),
    }


def run_network(name: str, settings: dict, eval_set: str, start_year: int) -> dict:
    """Huấn luyện một mạng nơ-ron đúng số epoch đã chọn (không dừng sớm) rồi dự báo giai đoạn đánh giá."""
    from src.dl import FUTURE_CHANNELS, PAST_CHANNELS, TrainConfig, daily_origins, make_dl_data, network_frame, predict_network, train_network, training_origins

    data = get_data()
    fit_start, fit_end, eval_end = periods(eval_set, start_year)
    d = make_dl_data(data, fit_end, CFG, fit_start=fit_start)
    train_origins = training_origins(d, fit_end, CFG, fit_start=fit_start)
    eval_origins = daily_origins(d, fit_end, eval_end, CFG)
    tc = TrainConfig(model=name, hidden=settings["hidden"], layers=settings["layers"], lr=settings["lr"], residual=settings["residual"])
    started = time.perf_counter()
    model, _ = train_network(tc, d, train_origins, None, seed=CFG.seed, cfg=CFG, replay_lr=[settings["lr"]] * settings["epochs"])
    prediction = predict_network(model, d, eval_origins, CFG)
    return {
        "frame": network_frame(name, prediction, d, eval_origins, data, CFG),
        "seconds": time.perf_counter() - started,
        "n_train": len(train_origins),
        "n_features": len(PAST_CHANNELS) + len(FUTURE_CHANNELS),
    }


def reference_frames(times: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """Hai mốc so sánh trên đúng các giờ được đánh giá: naive "cùng giờ hôm qua" và dự báo của đơn vị vận hành."""
    data = get_data()
    return {
        "Naive: cùng giờ hôm qua": forecast_frame("naive_24h", times, naive_forecast(data["load"], times, 24), data, CFG),
        "Dự báo của đơn vị vận hành": forecast_frame("tso", times, data.loc[times, "tso_forecast"], data, CFG),
    }


def mase_scale() -> float:
    """Thang đo của MASE: MAE của naive 24 giờ trên giai đoạn train 2015-2017, như trong pipeline."""
    data = get_data()
    train = data[data.index < CFG.val_start]
    return naive_scale(train["load"].mask(train["is_imputed"]), CFG.naive_period)


# ----- Biểu đồ -----


def plot_week(frames: dict[str, pd.DataFrame], start: pd.Timestamp):
    """Phụ tải thực tế và các dự báo trong 7 ngày kể từ ``start``."""
    data = get_data()
    week = pd.date_range(start, periods=7 * 24, freq="h")
    fig, ax = plt.subplots(figsize=(FIG_W * 1.3, 3.2))
    x = local_naive(week)
    ax.plot(x, data.loc[week, "load"] / 1000, color=INK, linewidth=1.8, label="Thực tế")
    for (label, frame), color in zip(frames.items(), (BLUE, MUTED)):
        ax.plot(x, frame.set_index("time")["y_pred"].reindex(week) / 1000, color=color, linewidth=1.3, label=label)
    ax.set_ylabel("Phụ tải (GW)")
    date_axis(ax)
    legend_below(ax, ncol=3)
    return fig


def plot_error_by_hour(frames: dict[str, pd.DataFrame]):
    """MAE theo giờ địa phương trong ngày của từng dự báo."""
    fig, ax = plt.subplots(figsize=(FIG_W * 1.3, 3.0))
    for (label, frame), color in zip(frames.items(), (BLUE, MUTED)):
        valid = frame[~frame["is_imputed"] & frame["y_pred"].notna()]
        hour = pd.DatetimeIndex(valid["time"]).tz_convert(CFG.tz_local).hour
        by_hour = (valid["y_true"] - valid["y_pred"]).abs().groupby(hour).mean()
        ax.plot(by_hour.index, by_hour.values, color=color, label=label)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Giờ địa phương của giờ được dự báo")
    ax.set_ylabel("MAE (MW)")
    legend_below(ax, ncol=2, y=-0.22)
    return fig


# ----- Giao diện -----

st.set_page_config(page_title="Dự báo phụ tải điện Pháp", layout="wide")
st.title("Dự báo phụ tải điện Pháp theo giờ cho ngày kế tiếp")
st.caption("Chọn dữ liệu, đặc trưng, mô hình và cấu hình ở cột bên trái, rồi bấm nút để huấn luyện và đánh giá.")

if not CFG.processed_path.exists():
    st.error("Chưa có dữ liệu đã làm sạch. Hãy chạy `python main.py --step data` trước.")
    st.stop()

with st.sidebar:
    st.header("1. Dữ liệu")
    eval_set = st.radio("Đánh giá trên", list(EVAL_SETS), format_func=EVAL_SETS.get, key="eval_set")
    start_year = st.selectbox("Huấn luyện từ đầu năm", [2015, 2016, 2017], key="start_year", help="Bắt đầu muộn hơn thì mô hình có ít dữ liệu hơn.")
    conservative = st.checkbox("Số đo phụ tải về trễ thêm 24 giờ", help="Mô phỏng điều kiện thận trọng: lúc ra dự báo chưa có số đo của ngày liền trước. Chỉ áp dụng cho Classic ML.")

    st.header("2. Mô hình")
    model_name = st.selectbox("Mô hình", list(MODELS), index=3, format_func=MODELS.get, key="model")
    is_network = model_name in NETWORKS

    if is_network:
        st.caption("Mạng nơ-ron đọc thẳng 168 giờ quá khứ và lịch, thời tiết của ngày cần dự báo, nên không dùng mục chọn nhóm đặc trưng.")
        group_names = list(GROUPS)
    else:
        st.header("3. Đặc trưng")
        group_names = st.multiselect("Nhóm đặc trưng", list(GROUPS), default=list(GROUPS), format_func=GROUPS.get, key="groups")

    st.header("4. Cấu hình" if not is_network else "3. Cấu hình")
    params, settings = {}, {}
    if model_name == "ridge":
        params["alpha"] = st.select_slider("Hệ số điều chuẩn alpha", options=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0], value=1.0)
    elif model_name == "rf":
        params["max_depth"] = st.slider("Độ sâu tối đa của cây", 5, 30, 20)
        params["min_samples_leaf"] = st.slider("Số mẫu tối thiểu ở mỗi lá", 1, 20, 5)
    elif model_name == "xgb":
        params["n_estimators"] = st.slider("Số cây", 100, 3000, 500, step=100)
        params["learning_rate"] = st.select_slider("Tốc độ học", options=[0.01, 0.02, 0.05, 0.1, 0.2], value=0.05)
        params["max_depth"] = st.slider("Độ sâu tối đa của cây", 3, 8, 6)
    elif model_name == "lgbm":
        params["n_estimators"] = st.slider("Số cây", 100, 3000, 500, step=100)
        params["learning_rate"] = st.select_slider("Tốc độ học", options=[0.01, 0.02, 0.05, 0.1, 0.2], value=0.05)
        params["num_leaves"] = st.slider("Số lá tối đa của mỗi cây", 7, 127, 31)
    else:
        settings["hidden"] = st.select_slider("Số nút ẩn", options=[64, 128, 256, 512] if model_name == "mlp" else [32, 64, 128, 192], value=256 if model_name == "mlp" else 64)
        settings["layers"] = st.slider("Số tầng", 1, 3, 2 if model_name == "mlp" else 1)
        settings["epochs"] = st.slider("Số epoch", 2, 50, 20, help="Mỗi epoch duyệt một lượt toàn bộ dữ liệu huấn luyện. Càng nhiều thì càng lâu và thường càng chính xác.")
        settings["lr"] = st.select_slider("Learning rate", options=[0.0003, 0.001, 0.003], value=0.001)
        settings["residual"] = st.checkbox("Học phần hiệu chỉnh so với cùng giờ hôm qua", value=model_name == "mlp")
    if model_name in ("rf", "xgb", "lgbm"):
        if st.checkbox("Học mức chênh so với cùng giờ hôm qua", value=True, help="Thay vì học thẳng mức phụ tải. Cần có nhóm đặc trưng 'Phụ tải trễ'."):
            params["target"] = "diff"

    run = st.button("Huấn luyện và đánh giá", type="primary", key="run")

# Kiểm tra những lựa chọn không chạy được trước khi huấn luyện.
problem = None
if not is_network:
    if not group_names:
        problem = "Hãy chọn ít nhất một nhóm đặc trưng."
    elif model_name == "ridge" and "calendar" not in group_names:
        problem = "Ridge cần nhóm 'Lịch' (mỗi giờ trong ngày có một mô hình riêng)."
    elif params.get("target") == "diff" and "lag" not in group_names:
        problem = "Muốn học mức chênh so với hôm qua thì phải có nhóm 'Phụ tải trễ'."

if run and problem:
    st.warning(problem)
elif run:
    min_lag = 48 if conservative and not is_network else 24
    with st.spinner(f"Đang huấn luyện {MODELS[model_name]} ..."):
        result = run_network(model_name, settings, eval_set, start_year) if is_network else run_classic(model_name, params, group_names, min_lag, eval_set, start_year)
    result.update(label=MODELS[model_name], eval_set=eval_set, scores=score(result["frame"], mase_scale()))
    st.session_state["result"] = result
    history = st.session_state.setdefault("history", [])
    history.append(
        {
            "mô hình": MODELS[model_name],
            "đánh giá trên": "validation 2018" if eval_set == "val" else "test 2019",
            "huấn luyện từ": start_year,
            "cấu hình": ", ".join(f"{k}={v}" for k, v in (settings if is_network else params).items()),
            "nhóm đặc trưng": "kênh của mạng" if is_network else ", ".join(GROUPS[g] for g in group_names),
            "phụ tải trễ thêm 24 giờ": "có" if min_lag == 48 else "không",
            "MAE (MW)": result["scores"]["MAE"],
            "MAPE (%)": result["scores"]["MAPE"],
            "giây": result["seconds"],
        }
    )

tab_run, tab_saved = st.tabs(["Kết quả của lần chạy", "Kết quả đầy đủ đã lưu của pipeline"])

with tab_run:
    result = st.session_state.get("result")
    if result is None:
        st.info("Chưa có lần chạy nào. Chọn cấu hình ở cột bên trái rồi bấm **Huấn luyện và đánh giá**.")
    else:
        frame, scores = result["frame"], result["scores"]
        times = pd.DatetimeIndex(frame["time"])
        references = reference_frames(times)
        scale = mase_scale()
        table = pd.DataFrame({result["label"]: scores, **{label: score(reference, scale) for label, reference in references.items()}}).T
        table = table.rename(columns={"MAE": "MAE (MW)", "RMSE": "RMSE (MW)", "MAPE": "MAPE (%)", "n_hours": "số giờ được chấm"})

        st.subheader(f"{result['label']} trên {'validation 2018' if result['eval_set'] == 'val' else 'test 2019'}")
        naive_mae = table.loc["Naive: cùng giờ hôm qua", "MAE (MW)"]
        columns = st.columns(4)
        columns[0].metric("MAE", f"{scores['MAE']:.0f} MW", f"{100 * (scores['MAE'] / naive_mae - 1):.0f}% so với naive", delta_color="inverse")
        columns[1].metric("RMSE", f"{scores['RMSE']:.0f} MW")
        columns[2].metric("MAPE", f"{scores['MAPE']:.2f} %")
        columns[3].metric("MASE", f"{scores['MASE']:.2f}")
        st.caption(f"Huấn luyện trên {result['n_train']} mẫu với {result['n_features']} đặc trưng (hoặc kênh đầu vào) trong {result['seconds']:.1f} giây. Cả bốn chỉ số: càng thấp càng chính xác.")

        st.markdown("**So với hai mốc trên cùng các giờ**")
        st.dataframe(table.round(2))

        st.markdown("**Một tuần dự báo**")
        first_day, last_day = times[0].tz_convert(CFG.tz_local).date() + pd.Timedelta(days=1), times[-1].tz_convert(CFG.tz_local).date() - pd.Timedelta(days=7)
        chosen = st.date_input("Tuần bắt đầu từ ngày", value=first_day + pd.Timedelta(days=20), min_value=first_day, max_value=last_day)
        week_start = pd.Timestamp(chosen, tz="UTC") - pd.Timedelta(hours=1)  # gốc dự báo 23:00 UTC của ngày liền trước
        shown = {result["label"]: frame, "Dự báo của đơn vị vận hành": references["Dự báo của đơn vị vận hành"]}
        st.pyplot(plot_week(shown, week_start))

        st.markdown("**Sai số theo giờ trong ngày**")
        st.pyplot(plot_error_by_hour(shown))

        st.download_button("Tải dự báo về (CSV)", frame.to_csv(index=False).encode("utf-8"), file_name=f"du_bao_{frame['model'].iloc[0]}.csv", mime="text/csv")

    if st.session_state.get("history"):
        st.subheader("Các lần chạy trong phiên này")
        st.dataframe(pd.DataFrame(st.session_state["history"]).round(2))

with tab_saved:
    scores_path = CFG.results_dir / "09_test_scores.csv"
    if not scores_path.exists():
        st.info("Chưa có kết quả đã lưu. Hãy chạy `python main.py` (chế độ full) để tạo.")
    else:
        from src.backtest import MODEL_LABELS

        st.markdown("Kết quả của pipeline đầy đủ trên test 2019: mọi mô hình đã được tinh chỉnh siêu tham số, mạng nơ-ron là trung bình của 3 lần huấn luyện.")
        saved = pd.read_csv(scores_path, index_col=0)[["MAE", "RMSE", "MAPE", "MASE", "MAE CI thấp", "MAE CI cao"]]
        saved = saved.rename(index=MODEL_LABELS, columns={"MAE": "MAE (MW)", "RMSE": "RMSE (MW)", "MAPE": "MAPE (%)", "MAE CI thấp": "MAE: cận dưới 95%", "MAE CI cao": "MAE: cận trên 95%"})
        st.dataframe(saved.round(2))
        for name, caption in (("09_test_mae", "Sai số của mọi mô hình trên năm 2019"), ("09_test_week", "Một tuần mùa đông trong tập test"), ("07_low_data", "Fine-tuning khi nước đích có ít dữ liệu")):
            path = CFG.figures_dir / f"{name}.png"
            if path.exists():
                st.image(str(path), caption=caption)
