"""Bước 8 - Giải thích mô hình.

Ba công cụ, dùng trên dữ liệu validation (2018):

- **SHAP** cho mô hình cây: phân rã từng dự báo thành đóng góp của từng đặc trưng,
  cộng lại đúng bằng dự báo trừ đi dự báo trung bình.
- **Permutation importance**: xáo trộn một nhóm đầu vào giữa các mẫu rồi đo sai số
  tăng bao nhiêu. Không phụ thuộc loại mô hình nên dùng được cho cả cây lẫn mạng nơ-ron.
- **Integrated Gradients** cho mạng nơ-ron: tích phân gradient dọc đường đi từ một
  đầu vào nền (đầu vào trung bình) tới đầu vào thật, cho biết mạng dựa vào giờ nào,
  kênh nào trong 168 giờ quá khứ.
"""

import numpy as np
import pandas as pd
import shap
import torch

from src.backtest import MODEL_LABELS
from src.config import CFG, Config
from src.data import load_processed
from src.dl import DL_MODELS, FUTURE_CHANNELS, PAST_CHANNELS, daily_origins, get_batch, load_network, make_dl_data
from src.features import all_features, build_features
from src.metrics import mae
from src.ml import AnchoredRegressor, fit_predict
from src.plots import BLUE, FIG_W, INK_2, RED, load_json, plt, save_fig, save_table, show_table
from src.transfer import TRANSFER_MODEL

GROUP_LABELS = {"calendar": "Lịch", "holiday": "Ngày lễ", "lag": "Phụ tải trễ", "origin": "Thống kê tại gốc", "weather": "Thời tiết"}

# %% Mô hình cây: SHAP và permutation importance


def tree_shap(model, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Giá trị SHAP của từng dòng, từng đặc trưng (đơn vị MW) và dự báo trung bình làm mốc."""
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X)
    return np.asarray(values), float(np.ravel(explainer.expected_value)[0])


def shap_importance(values: np.ndarray, features: list[str], groups: dict[str, list[str]]) -> tuple[pd.Series, pd.Series]:
    """Độ quan trọng toàn cục: trung bình trị tuyệt đối SHAP theo từng đặc trưng và theo từng nhóm."""
    per_feature = pd.Series(np.abs(values).mean(axis=0), index=features).sort_values(ascending=False)
    per_group = pd.Series({name: np.abs(values[:, [features.index(c) for c in columns]].sum(axis=1)).mean() for name, columns in groups.items()})
    return per_feature, per_group


def permutation_by_group(predict, X: pd.DataFrame, y: np.ndarray, groups: dict[str, list[str]], n_repeats: int = 5, seed: int = 0) -> pd.Series:
    """MAE tăng bao nhiêu (MW) khi xáo trộn cả một nhóm đặc trưng giữa các dòng.

    Xáo trộn cả nhóm cùng lúc (giữ nguyên quan hệ giữa các cột trong nhóm) vì các đặc
    trưng trong một nhóm tương quan mạnh: xáo từng cột riêng lẻ thì cột còn lại bù được.

    ``predict`` và ``y`` phải cùng một đại lượng. Với mô hình học mức chênh, bước này
    truyền vào mô hình cây bên trong và mức chênh thật, nên con số đo được là mức độ mô
    hình cây dựa vào từng nhóm để giải thích mức chênh; mốc "cùng giờ hôm qua" được cộng
    vào sau và không bị xáo trộn.
    """
    rng = np.random.default_rng(seed)
    base = mae(y, predict(X))
    increase = {}
    for name, columns in groups.items():
        scores = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            shuffled[columns] = X[columns].to_numpy()[rng.permutation(len(X))]
            scores.append(mae(y, predict(shuffled)))
        increase[name] = float(np.mean(scores) - base)
    return pd.Series(increase)


def plot_shap_summary(per_feature: pd.Series, per_group: pd.Series, name: str = "08_shap_importance") -> None:
    """Hai khung: 15 đặc trưng quan trọng nhất và tổng theo nhóm."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(FIG_W, 3.6), width_ratios=[1.3, 1])
    top = per_feature.head(15)[::-1]
    left.barh(top.index, top.values, color=BLUE, height=0.6)
    left.set_xlabel("Trung bình |SHAP| (MW)")
    left.set_title("15 đặc trưng quan trọng nhất")
    left.grid(axis="y", visible=False)
    ordered = per_group.sort_values()
    bars = right.barh([GROUP_LABELS[g] for g in ordered.index], ordered.values, color=BLUE, height=0.5)
    right.bar_label(bars, labels=[f"{v:.0f}" for v in ordered.values], padding=3, fontsize=7.5, color=INK_2)
    right.set_xlabel("Trung bình |tổng SHAP của nhóm| (MW)")
    right.set_title("Theo nhóm")
    right.grid(axis="y", visible=False)
    right.set_xlim(0, ordered.max() * 1.18)
    fig.tight_layout()
    save_fig(fig, name)


def plot_shap_dependence(values: np.ndarray, X: pd.DataFrame, panels: list[tuple[str, str]], name: str = "08_shap_dependence") -> None:
    """Đồ thị phụ thuộc: giá trị của một đặc trưng (trục hoành) và đóng góp SHAP của nó (trục tung)."""
    fig, axes = plt.subplots(1, len(panels), figsize=(FIG_W, 2.9))
    for ax, (feature, label) in zip(np.atleast_1d(axes), panels):
        ax.scatter(X[feature], values[:, list(X.columns).index(feature)], s=5, color=BLUE, alpha=0.35, linewidths=0)
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_xlabel(label)
        ax.set_title(feature, fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel("Đóng góp SHAP (MW)")
    fig.tight_layout()
    save_fig(fig, name)


def plot_local_explanation(values: np.ndarray, X: pd.DataFrame, row: int, base_value: float, title: str, anchor_value: float | None = None, name: str = "08_shap_local", top: int = 10) -> None:
    """Giải thích một dự báo cụ thể: các đặc trưng kéo dự báo lên (đỏ) hay xuống (xanh).

    Nếu mô hình học mức chênh so với hôm qua (``anchor_value`` là phụ tải cùng giờ hôm qua)
    thì: dự báo = cùng giờ hôm qua + mức chênh trung bình + tổng các đóng góp.
    """
    contribution = pd.Series(values[row], index=X.columns)
    chosen = contribution.reindex(contribution.abs().sort_values(ascending=False).head(top).index)[::-1]
    values_text = [f"{v:.0f}" if abs(v) >= 1000 or float(v).is_integer() else f"{v:.3g}" for v in X.iloc[row][chosen.index]]
    labels = [f"{feature} = {text}" for feature, text in zip(chosen.index, values_text)]
    fig, ax = plt.subplots(figsize=(FIG_W, 3.6))
    ax.barh(labels, chosen.values, color=[RED if v > 0 else BLUE for v in chosen.values], height=0.6)
    ax.axvline(0, color=INK_2, linewidth=0.8)
    ax.set_xlabel("Đóng góp vào dự báo (MW): đỏ kéo lên, xanh kéo xuống")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    total = contribution.sum()
    if anchor_value is None:
        note = f"Dự báo trung bình {base_value:.0f} MW, cộng tổng đóng góp {total:+.0f} MW, ra dự báo {base_value + total:.0f} MW."
    else:
        note = (
            f"Cùng giờ hôm qua {anchor_value:.0f} MW, cộng mức chênh trung bình {base_value:+.0f} MW, "
            f"cộng tổng đóng góp {total:+.0f} MW, ra dự báo {anchor_value + base_value + total:.0f} MW."
        )
    ax.annotate(note, (0.0, -0.24), xycoords="axes fraction", ha="left", va="top", fontsize=7.5, color=INK_2, annotation_clip=False)
    save_fig(fig, name)


# %% Mạng nơ-ron: Integrated Gradients và permutation importance


def integrated_gradients(model: torch.nn.Module, past: torch.Tensor, future: torch.Tensor, steps: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Integrated Gradients của tổng 24 giá trị dự báo đối với hai khối đầu vào.

    Đầu vào nền là tensor 0. Với các kênh đã chuẩn hóa (phụ tải, nhiệt độ, bức xạ) và các
    kênh sin/cos, 0 là giá trị trung bình; với các cờ 0/1, 0 nghĩa là "ngày làm việc, không
    phải ngày lễ". Điểm đóng góp vì thế đo mức lệch của đầu ra so với một ngày làm việc có
    phụ tải và thời tiết ở mức trung bình. Với mỗi mẫu, đi từ nền tới đầu vào thật theo
    ``steps`` bước, lấy trung bình gradient dọc đường rồi nhân với (đầu vào - nền). Tính
    chất kiểm tra được: tổng mọi điểm đóng góp bằng đầu ra thật trừ đầu ra tại nền.
    """
    model.eval()
    grad_past, grad_future = torch.zeros_like(past), torch.zeros_like(future)
    for alpha in (torch.arange(steps, dtype=past.dtype) + 0.5) / steps:
        p = (alpha * past).detach().requires_grad_(True)
        f = (alpha * future).detach().requires_grad_(True)
        gp, gf = torch.autograd.grad(model(p, f).sum(), (p, f))
        grad_past, grad_future = grad_past + gp, grad_future + gf
    return past * grad_past / steps, future * grad_future / steps


INPUT_GROUPS = {
    "Phụ tải quá khứ": ("past", ["load"]),
    "Nhiệt độ quá khứ": ("past", ["temp"]),
    "Lịch quá khứ": ("past", ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_offday"]),
    "Thời tiết ngày đích": ("future", ["temp", "temp_ewm", "rad_total"]),
    "Lịch ngày đích": ("future", ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]),
    "Ngày nghỉ, ngày lễ của ngày đích": ("future", ["is_offday", "is_holiday", "is_bridge", "is_year_end"]),
}


def channel_indices(block: str, channels: list[str]) -> list[int]:
    names = PAST_CHANNELS if block == "past" else FUTURE_CHANNELS
    return [names.index(c) for c in channels]


@torch.no_grad()
def network_permutation(model: torch.nn.Module, past: torch.Tensor, future: torch.Tensor, target_mw: np.ndarray, valid: np.ndarray, load_mean: float, load_std: float, n_repeats: int = 5, seed: int = 0) -> pd.Series:
    """MAE của mạng tăng bao nhiêu (MW) khi xáo trộn một nhóm kênh đầu vào giữa các mẫu.

    ``valid`` đánh dấu các giờ đích là số đo gốc; như mọi chỉ số khác, giờ được điền không tính vào MAE.
    """
    model.eval()
    generator = torch.Generator().manual_seed(seed)

    def error(p: torch.Tensor, f: torch.Tensor) -> float:
        prediction = (model(p, f) * load_std + load_mean).cpu().numpy()
        return mae(target_mw[valid], prediction[valid])

    base = error(past, future)
    increase = {}
    for label, (block, channels) in INPUT_GROUPS.items():
        index = channel_indices(block, channels)
        scores = []
        for _ in range(n_repeats):
            order = torch.randperm(len(past), generator=generator).to(past.device)
            p, f = past.clone(), future.clone()
            if block == "past":
                p[:, :, index] = past[order][:, :, index]
            else:
                f[:, :, index] = future[order][:, :, index]
            scores.append(error(p, f))
        increase[label] = float(np.mean(scores) - base)
    return pd.Series(increase)


def plot_network_attribution(attr_past: np.ndarray, shares: pd.Series, model_label: str, name: str = "08_ig_network") -> None:
    """Trái: mạng dựa vào giờ nào của phụ tải quá khứ. Phải: tỷ trọng đóng góp của từng nhóm đầu vào."""
    lookback = attr_past.shape[1]
    by_hour = np.abs(attr_past[:, :, 0]).mean(axis=0)
    fig, (left, right) = plt.subplots(1, 2, figsize=(FIG_W, 3.0), width_ratios=[1.35, 1])
    left.plot(np.arange(-lookback, 0), by_hour / by_hour.sum() * 100, color=BLUE, linewidth=1.2)
    left.set_xticks(range(-168, 1, 24))
    left.set_xlabel("Số giờ trước gốc dự báo")
    left.set_ylabel("Tỷ trọng đóng góp (%)")
    left.set_title(f"{model_label}: giờ nào của phụ tải quá khứ được dùng")
    ordered = shares.sort_values()
    bars = right.barh(ordered.index, ordered.values, color=BLUE, height=0.55)
    right.bar_label(bars, labels=[f"{v:.0f}%" for v in ordered.values], padding=3, fontsize=7.5, color=INK_2)
    right.set_xlim(0, ordered.max() * 1.2)
    right.set_xlabel("Tỷ trọng trong tổng |đóng góp| (%)")
    right.set_title("Theo nhóm đầu vào")
    right.grid(axis="y", visible=False)
    fig.tight_layout()
    save_fig(fig, name)


if __name__ == "__main__":
    # %% [markdown]
    # ### 8.1 Mô hình cây: SHAP
    #
    # Giải thích mô hình cây tốt nhất trên validation. Mô hình được huấn luyện lại trên
    # 2015-2017 với siêu tham số đã chọn ở bước 5, rồi tính SHAP trên một mẫu ngẫu nhiên
    # của năm 2018.
    #
    # Lưu ý khi đọc: nếu ở bước 5 Optuna chọn cho mô hình học **mức chênh so với cùng giờ
    # hôm qua**, thì SHAP giải thích chính mức chênh đó, tức trả lời câu hỏi "vì sao hôm nay
    # khác hôm qua" chứ không phải "vì sao phụ tải cao hay thấp".

    # %%
    data = load_processed(CFG)
    frame, groups = build_features(data, CFG)
    features = all_features(groups)
    tuning = load_json("05_ml_tuning")
    val_scores = pd.read_csv(CFG.results_dir / "07_all_val.csv", index_col=0)
    tree_name = val_scores.loc[["rf", "xgb", "lgbm"], "MAE"].idxmin()
    is_train, is_val = frame["split"] == "train", frame["split"] == "val"
    _, fitted = fit_predict(tree_name, tuning[tree_name]["params"], frame, features, is_train, is_val, CFG)
    anchored = isinstance(fitted, AnchoredRegressor)
    tree_model = fitted.model_ if anchored else fitted  # mô hình cây bên trong lớp bọc (nếu có)
    learned = "mức chênh so với cùng giờ hôm qua" if anchored else "mức phụ tải"
    val = frame[is_val & ~frame["is_imputed"]]
    sample = val.sample(min(CFG.budget.shap_rows, len(val)), random_state=CFG.seed).sort_index()
    X_sample = sample[features]
    shap_values, base_value = tree_shap(tree_model, X_sample)
    per_feature, per_group = shap_importance(shap_values, features, groups)
    print(f"Mô hình được giải thích: {MODEL_LABELS[tree_name]} | {len(sample)} dòng của năm 2018")
    print(f"Đại lượng mô hình học: {learned} | giá trị trung bình của đại lượng đó: {base_value:+.0f} MW")
    gap = np.abs(base_value + shap_values.sum(axis=1) - tree_model.predict(X_sample)).max()
    print(f"Kiểm tra tính cộng: sai lệch lớn nhất giữa (giá trị trung bình + tổng SHAP) và đầu ra của mô hình = {gap:.3f} MW")
    plot_shap_summary(per_feature, per_group)

    # %% [markdown]
    # Hai đặc trưng đứng đầu là thứ trong tuần (`dow`) và cờ ngày nghỉ (`is_offday`). Trong
    # 15 đặc trưng quan trọng nhất có hai đặc trưng được thêm ở vòng cải thiện của bước 5:
    # mức thay đổi của độ-ngày sưởi (`hdd_diff_d`, hạng 6) và của nhiệt độ có quán tính
    # (`temp_ewm_diff_d`, hạng 11).
    #
    # Đồ thị phụ thuộc cho thấy mô hình đã học quan hệ nào. Nếu hình dạng khớp với những gì
    # EDA chỉ ra (lạnh hơn hôm qua thì phụ tải cao hơn hôm qua) thì mô hình đáng tin hơn.

    # %%
    plot_shap_dependence(
        shap_values,
        X_sample,
        [("temp_diff_d", "Nhiệt độ so với cùng giờ hôm qua (°C)"), ("temp_diff_w", "Nhiệt độ so với cùng giờ tuần trước (°C)")],
    )

    # %% [markdown]
    # Giải thích cục bộ cho một giờ cụ thể: 12 giờ trưa ngày Quốc tế Lao động 1/5/2018 (thứ Ba).

    # %%
    holiday_noon = pd.Timestamp("2018-05-01 12:00", tz=CFG.tz_local).tz_convert("UTC")
    X_holiday = frame.loc[[holiday_noon], features]
    holiday_values, _ = tree_shap(tree_model, X_holiday)
    anchor_value = float(X_holiday[fitted.anchor_].iloc[0]) if anchored else None
    plot_local_explanation(holiday_values, X_holiday, 0, base_value, "Giải thích dự báo cho 12 giờ trưa ngày lễ 1/5/2018", anchor_value)
    print(f"Thực tế: {frame.loc[holiday_noon, 'y']:.0f} MW | dự báo: {fitted.predict(X_holiday)[0]:.0f} MW")

    # %% [markdown]
    # ### 8.2 Đối chiếu SHAP với permutation importance
    #
    # Hai phương pháp đo theo hai cách khác nhau: SHAP phân rã đầu ra của mô hình, permutation
    # đo sai số tăng bao nhiêu khi xáo trộn một nhóm. Cả hai được tính trên cùng đại lượng mà
    # mô hình cây học. Nếu chúng xếp hạng các nhóm giống nhau thì kết luận về độ quan trọng
    # không phụ thuộc vào phương pháp.

    # %%
    learned_target = sample["y"].to_numpy() - (X_sample[fitted.anchor_].to_numpy() if anchored else 0.0)
    permutation = permutation_by_group(tree_model.predict, X_sample, learned_target, groups, seed=CFG.seed)
    group_table = pd.DataFrame({"SHAP: trung bình |tổng nhóm| (MW)": per_group, "Permutation: MAE tăng (MW)": permutation}).rename(index=GROUP_LABELS)
    group_table["hạng SHAP"] = group_table.iloc[:, 0].rank(ascending=False).astype(int)
    group_table["hạng permutation"] = group_table.iloc[:, 1].rank(ascending=False).astype(int)
    show_table(group_table.sort_values("hạng SHAP"), f"Độ quan trọng theo nhóm đặc trưng ({MODEL_LABELS[tree_name]})", digits=0)
    save_table(group_table, "08_group_importance_tree")
    save_table(per_feature.rename("mean_abs_shap").to_frame(), "08_shap_features")

    # %% [markdown]
    # Hai phương pháp xếp hạng năm nhóm giống hệt nhau: lịch, ngày lễ, thời tiết, thống kê
    # tại gốc, rồi phụ tải trễ.
    #
    # Nhóm phụ tải đứng cuối KHÔNG có nghĩa phụ tải quá khứ ít quan trọng. Mô hình học mức
    # chênh so với hôm qua, nên phần lớn thông tin của phụ tải quá khứ đã nằm trong mốc "cùng
    # giờ hôm qua" được cộng vào dự báo. Thứ mô hình còn phải giải thích là vì sao hôm nay
    # khác hôm qua, và câu trả lời chủ yếu nằm ở lịch (thứ Hai khác Chủ nhật), ngày lễ và
    # thay đổi của thời tiết.

    # %% [markdown]
    # ### 8.3 Mạng nơ-ron: Integrated Gradients
    #
    # Giải thích mạng tốt nhất trên validation. Câu hỏi: trong 168 giờ quá khứ đưa vào, mạng
    # thật sự dùng những giờ nào?

    # %%
    dl_name = val_scores.loc[[*DL_MODELS, TRANSFER_MODEL], "MAE"].idxmin()
    seed = CFG.budget.dl_seeds[0]
    cpu = torch.device("cpu")  # tính gradient theo đầu vào của mạng hồi quy ở chế độ đánh giá cần chạy trên CPU
    network, network_config = load_network(f"{dl_name}_s{seed}", CFG, cpu)
    d = make_dl_data(data, CFG.val_start, CFG, cpu)
    val_origins = daily_origins(d, CFG.val_start, CFG.test_start, CFG)
    rng = np.random.default_rng(CFG.seed)
    chosen = np.sort(rng.choice(val_origins, size=min(CFG.budget.ig_samples, len(val_origins)), replace=False))
    past, future, target, _ = get_batch(d, torch.as_tensor(chosen), CFG)
    attr_past, attr_future = integrated_gradients(network, past, future, steps=128)
    with torch.no_grad():
        difference = network(past, future).sum(dim=1) - network(torch.zeros_like(past), torch.zeros_like(future)).sum(dim=1)
    total = attr_past.sum(dim=(1, 2)) + attr_future.sum(dim=(1, 2))
    # So với độ lớn TRUNG BÌNH của (đầu ra - đầu ra nền): chia cho từng mẫu sẽ vô nghĩa ở những ngày hiệu này gần 0.
    gap = (total - difference).abs().max().item() / difference.abs().mean().item()
    output_kind = "phần hiệu chỉnh cộng vào phụ tải của 24 giờ gần nhất" if network_config.residual else "trực tiếp mức phụ tải"
    print(f"Mạng được giải thích: {MODEL_LABELS[dl_name]} (seed {seed}) | {len(chosen)} ngày của năm 2018 | mạng dự báo {output_kind}")
    print(f"Kiểm tra tính đầy đủ: sai lệch lớn nhất giữa tổng đóng góp và (đầu ra - đầu ra nền) bằng {gap:.2%} độ lớn trung bình của hiệu đó")

    magnitude = {"past": attr_past.abs().mean(dim=0).sum(dim=0).numpy(), "future": attr_future.abs().mean(dim=0).sum(dim=0).numpy()}
    shares = pd.Series({label: float(magnitude[block][channel_indices(block, channels)].sum()) for label, (block, channels) in INPUT_GROUPS.items()})
    shares = 100 * shares / shares.sum()
    plot_network_attribution(attr_past.numpy(), shares, MODEL_LABELS[dl_name])

    # %% [markdown]
    # Đối chiếu bằng permutation importance trên toàn bộ 365 ngày của validation.

    # %%
    past_all, future_all, target_all, valid_all = get_batch(d, torch.as_tensor(val_origins), CFG)
    target_mw = (target_all * d.load_std + d.load_mean).numpy()
    network_importance = network_permutation(network, past_all, future_all, target_mw, valid_all.numpy() > 0, d.load_mean, d.load_std, seed=CFG.seed)
    network_table = pd.DataFrame({"Integrated Gradients: tỷ trọng (%)": shares, "Permutation: MAE tăng (MW)": network_importance})
    show_table(network_table.sort_values("Permutation: MAE tăng (MW)", ascending=False), f"Độ quan trọng theo nhóm đầu vào ({MODEL_LABELS[dl_name]})", digits=1)
    save_table(network_table, "08_group_importance_network")

    # %% [markdown]
    # Ba nhận xét:
    #
    # - Trong 168 giờ được đưa vào, mạng dựa chủ yếu vào **vài giờ cuối cùng trước gốc dự
    #   báo** (riêng giờ cuối chiếm hơn 20% đóng góp của kênh phụ tải), kèm một đỉnh nhỏ quanh
    #   24 giờ trước; các ngày xa hơn đóng góp rất ít. Mạng được giải thích dự báo trực tiếp
    #   mức phụ tải, nên nó cần mức phụ tải gần nhất để định mức cho cả ngày kế tiếp. Kết quả
    #   này gợi ý rằng có thể rút ngắn cửa sổ đầu vào.
    # - Permutation xếp **phụ tải quá khứ** đứng đầu với khoảng cách rất xa (xáo trộn nó làm
    #   sai số tăng khoảng 8000 MW), rồi tới **thời tiết của ngày đích** (khoảng 3500 MW) và
    #   cờ ngày nghỉ, ngày lễ (khoảng 2100 MW).
    # - Hai phép đo không xếp hạng giống nhau vì chúng đo hai thứ khác nhau. Integrated
    #   Gradients đo độ lớn đóng góp trung bình so với một ngày nền; permutation đo thiệt hại
    #   khi mất thông tin. Hai nhóm kênh lịch (giờ, thứ) có tỷ trọng Integrated Gradients cao
    #   (27% và 23%), nhưng xáo trộn chúng chỉ làm sai số tăng khoảng 900 MW. Ngược lại, ngày
    #   lễ hiếm nên đóng góp trung bình nhỏ (4%), nhưng thiếu cờ ngày lễ thì mạng sai nặng
    #   đúng vào những ngày đó.
