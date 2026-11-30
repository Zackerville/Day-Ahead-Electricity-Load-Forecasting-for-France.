"""Bước 7 - Học chuyển giao và fine-tuning: huấn luyện trước trên các nước khác rồi tinh chỉnh cho Pháp.

Phụ tải điện của các nước châu Âu tuân theo cùng những quy luật: chu kỳ ngày và tuần,
ngày nghỉ, phụ thuộc nhiệt độ. Bước này kiểm tra xem kiến thức học từ 8 nước khác có
giúp dự báo phụ tải Pháp không, theo ba giai đoạn:

1. **Huấn luyện trước** (pre-training): mạng GRU của bước 6 được huấn luyện trên dữ
   liệu gộp của 8 nước nguồn. Dữ liệu Pháp không tham gia giai đoạn này.
2. **Fine-tuning**: xuất phát từ trọng số đã huấn luyện trước, huấn luyện tiếp trên dữ
   liệu Pháp. So sánh bốn chiến lược: tinh chỉnh toàn bộ mạng, đóng băng encoder, chỉ
   huấn luyện lớp đầu ra, và đặt learning rate nhỏ dần cho các tầng gần đầu vào.
3. **Thí nghiệm ít dữ liệu**: lặp lại so sánh khi Pháp chỉ có 1, 3 hoặc 12 tháng dữ
   liệu, là tình huống mà học chuyển giao được kỳ vọng có ích nhất.

Chống rò rỉ: các nước nguồn chỉ dùng dữ liệu của cùng giai đoạn huấn luyện như Pháp
(không dùng năm validation hay năm test của bất kỳ nước nào), và mỗi nước được chuẩn
hóa bằng thống kê của chính nó trong giai đoạn đó.
"""

import time
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from src.backtest import MODEL_LABELS, load_predictions, save_predictions
from src.config import CFG, Config
from src.data import clean, load_processed, load_raw_countries
from src.dl import DEVICE, DL_MODELS, DLData, TrainConfig, daily_origins, make_dl_data, network_frame, predict_network, restore_network, save_network, train_network, training_origins, validation_mae
from src.metrics import score, score_table
from src.plots import AQUA, BLUE, FIG_W, MUTED, ORANGE, SERIES, legend_below, load_json, plt, save_fig, save_json, save_table, show_table

TRANSFER_MODEL = "gru_ft"  # tên của mô hình fine-tuning trong các bảng dự báo

# %% Dữ liệu của các nước nguồn


def load_sources(cfg: Config = CFG) -> dict[str, tuple[pd.DataFrame, Config]]:
    """Đọc và làm sạch dữ liệu các nước nguồn bằng đúng quy trình của bước 1.

    Trả về ``{mã nước: (bảng theo giờ, cấu hình của nước đó)}``. Cấu hình của mỗi nước chỉ
    khác ở mã nước và múi giờ, để các kênh lịch và ngày lễ được tính theo giờ địa phương
    và lịch nghỉ của chính nước đó.
    """
    raw = load_raw_countries([code for code, _ in cfg.source_countries], cfg)
    return {code: (clean(raw[code], cfg), replace(cfg, country=code, tz_local=zone)) for code, zone in cfg.source_countries}


def pool_sources(
    sources: dict[str, tuple[pd.DataFrame, Config]],
    fit_end: pd.Timestamp,
    cfg: Config = CFG,
    device: torch.device = DEVICE,
    val_start: pd.Timestamp | None = None,
) -> tuple[DLData, np.ndarray, np.ndarray | None]:
    """Chuẩn hóa từng nước theo thống kê của chính nó rồi nối tất cả thành một khối dữ liệu.

    Trả về ``(khối dữ liệu, gốc dự báo huấn luyện, gốc dự báo validation)``.

    - Mỗi nước được chuẩn hóa riêng nên phụ tải 6 GW của Bồ Đào Nha và 56 GW của Đức về
      cùng một thang: mạng học HÌNH DẠNG chung của phụ tải chứ không học độ lớn.
    - Nếu có ``val_start``: huấn luyện trên các giờ đích trước ``val_start``, validation
      ở gốc 23:00 UTC mỗi ngày trong ``[val_start, fit_end)``, và thống kê chuẩn hóa chỉ
      tính trước ``val_start``. Nếu không: dùng hết dữ liệu trước ``fit_end`` để huấn luyện.
    - Vị trí gốc dự báo của mỗi nước được cộng độ dời của nước đó trong khối. Một gốc luôn
      cách đầu chuỗi của nước mình ít nhất 168 giờ và cách cuối ít nhất 24 giờ, nên không
      cửa sổ nào vắt sang nước bên cạnh.
    - Gốc huấn luyện được lấy cách nhau ``cfg.pretrain_stride`` giờ (xem ``config.py``).
    """
    train_end = val_start if val_start is not None else fit_end
    parts, train_chunks, val_chunks, offset = [], [], [], 0
    for data, country_cfg in sources.values():
        part = make_dl_data(data, train_end, country_cfg, device)
        train_chunks.append(training_origins(part, train_end, cfg)[:: cfg.pretrain_stride] + offset)
        if val_start is not None:
            val_chunks.append(daily_origins(part, val_start, fit_end, cfg) + offset)
        parts.append(part)
        offset += len(part.times)
    pooled = DLData(
        past=torch.cat([p.past for p in parts]),
        future=torch.cat([p.future for p in parts]),
        load=torch.cat([p.load for p in parts]),
        valid=torch.cat([p.valid for p in parts]),
        load_mean=0.0,  # khối này đã ở đơn vị chuẩn hóa của từng nước,
        load_std=1.0,  # nên sai số đo trên nó cũng theo đơn vị chuẩn hóa
        times=parts[0].times.append([p.times for p in parts[1:]]),
    )
    return pooled, np.concatenate(train_chunks), (np.concatenate(val_chunks) if val_chunks else None)


# %% Các chiến lược fine-tuning

# Mỗi chiến lược là một cách chọn khối nào của mạng được cập nhật và với learning rate nào.
# Mạng GRU có ba khối: encoder (đọc 168 giờ quá khứ), decoder (đọc lịch và thời tiết của
# 24 giờ đích), head (lớp tuyến tính cho ra dự báo).
STRATEGIES = {
    "full": {},
    "freeze_encoder": {"trainable": ("decoder", "head")},
    "head_only": {"trainable": ("head",)},
    "layerwise_lr": {"lr_scale": {"encoder": 0.1, "decoder": 0.3}},
}
STRATEGY_LABELS = {
    "full": "Tinh chỉnh toàn bộ mạng",
    "freeze_encoder": "Đóng băng encoder",
    "head_only": "Chỉ huấn luyện lớp đầu ra",
    "layerwise_lr": "Learning rate nhỏ dần về phía đầu vào",
}


def fine_tune(
    tc: TrainConfig,
    strategy: str,
    lr_factor: float,
    init_state: dict,
    d: DLData,
    train_origins: np.ndarray,
    val_origins: np.ndarray | None = None,
    *,
    seed: int,
    cfg: Config = CFG,
    replay_lr: list[float] | None = None,
) -> tuple[torch.nn.Module, dict]:
    """Fine-tuning: xuất phát từ trọng số ``init_state``, huấn luyện tiếp trên dữ liệu đích.

    Learning rate khởi đầu là ``tc.lr * lr_factor``; thường chọn nhỏ hơn learning rate khi
    huấn luyện từ đầu để không xóa mất những gì mạng đã học. Mọi kỹ thuật khác (AdamW, giảm
    learning rate khi chững, early stopping, cắt gradient) giữ nguyên như bước 6.
    """
    return train_network(replace(tc, lr=tc.lr * lr_factor), d, train_origins, val_origins, seed=seed, cfg=cfg, replay_lr=replay_lr, init_state=init_state, **STRATEGIES[strategy])


def count_trainable(model: torch.nn.Module) -> int:
    """Số tham số của mạng được cập nhật khi huấn luyện (không bị đóng băng)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def repeat_to(origins: np.ndarray, size: int) -> np.ndarray:
    """Lặp lại danh sách gốc dự báo cho đủ ``size`` phần tử.

    Dùng trong thí nghiệm ít dữ liệu: nhờ vậy một epoch luôn có cùng số bước cập nhật
    dù tập huấn luyện nhỏ, và các quy tắc tính theo epoch (giảm learning rate, early
    stopping) có cùng ý nghĩa như khi huấn luyện trên dữ liệu đầy đủ.
    """
    return np.tile(origins, int(np.ceil(size / len(origins))))[:size]


def cpu_state(model: torch.nn.Module) -> dict:
    """Bản sao trọng số của mạng, đặt trên CPU, để dùng làm điểm xuất phát cho nhiều lần fine-tuning."""
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


if __name__ == "__main__":
    # %% [markdown]
    # ### 7.1 Dữ liệu của các nước nguồn
    #
    # Tám nước có số liệu phụ tải gần như đầy đủ trong cùng bộ dữ liệu OPSD. Mỗi nước đi qua
    # đúng quy trình làm sạch của bước 1 (giờ thiếu và giờ kẹt được điền nhân quả và bị loại
    # khỏi đích huấn luyện) và đúng cách dựng kênh đầu vào của bước 6, với lịch và ngày lễ
    # của chính nước đó.

    # %%
    data = load_processed(CFG)
    sources = load_sources(CFG)
    described = {**sources, f"{CFG.country} (nước đích)": (data, CFG)}
    source_table = pd.DataFrame.from_dict(
        {
            code: {
                "múi giờ": country_cfg.tz_local,
                "phụ tải trung bình (GW)": table["load"].mean() / 1000,
                "nhiệt độ trung bình (°C)": table["temp"].mean(),
                "số giờ được điền": int(table["is_imputed"].sum()),
            }
            for code, (table, country_cfg) in described.items()
        },
        orient="index",
    )
    show_table(source_table, "Các nước nguồn và nước đích, 2015-2019", digits=1)
    save_table(source_table, "07_sources")

    # %% [markdown]
    # ### 7.2 Huấn luyện trước trên 8 nước
    #
    # Dùng đúng kiến trúc và siêu tham số của GRU đã chọn ở bước 6, để hai mạng chỉ khác
    # nhau ở điểm xuất phát. Huấn luyện trên các giờ đích đến giữa năm 2017, dùng nửa cuối
    # 2017 của chính các nước nguồn để early stopping. Dữ liệu Pháp và năm 2018 của mọi nước
    # đều không được dùng ở đây. Mỗi seed huấn luyện trước một mạng riêng, để ba lần chạy của
    # mô hình fine-tuning độc lập với nhau y như ba lần chạy của GRU ở bước 6.
    #
    # Sai số ở giai đoạn này tính theo đơn vị chuẩn hóa (số lần độ lệch chuẩn của phụ tải
    # từng nước), vì khối dữ liệu gộp nhiều nước có độ lớn rất khác nhau.

    # %%
    training = load_json("06_dl_training")
    tc = TrainConfig(**training["gru"]["config"])
    d = make_dl_data(data, CFG.val_start, CFG)
    train_origins = training_origins(d, CFG.val_start, CFG)
    val_origins = daily_origins(d, CFG.val_start, CFG.test_start, CFG)
    pooled, pool_train, pool_val = pool_sources(sources, CFG.val_start, CFG, val_start=CFG.pretrain_cut)
    print(f"Mẫu huấn luyện trước: {len(pool_train)} (gốc dự báo cách nhau {CFG.pretrain_stride} giờ; riêng Pháp ở bước 6 có {len(train_origins)} mẫu) | mẫu validation của các nước nguồn: {len(pool_val)}")
    pretrained, pretrain_runs = {}, {}
    for seed in CFG.budget.dl_seeds:
        started = time.perf_counter()
        model, history = train_network(tc, pooled, pool_train, pool_val, seed=seed, cfg=CFG, max_epochs=CFG.budget.pretrain_max_epochs)
        pretrained[seed] = cpu_state(model)
        pretrain_runs[seed] = {"best_epoch": history["best_epoch"], "lr": history["lr"][: history["best_epoch"]], "val_mae_normalized": history["best_val_mae"]}
        print(f"seed {seed}: epoch tốt nhất {history['best_epoch']}/{len(history['val_mae'])}, MAE validation của các nước nguồn = {history['best_val_mae']:.4f} độ lệch chuẩn ({time.perf_counter() - started:.0f} giây)")

    # %% [markdown]
    # Phép thử đầu tiên: đưa mạng vừa huấn luyện trước sang dự báo cho Pháp mà **không
    # huấn luyện thêm gì** (zero-shot). Mạng chưa từng thấy dữ liệu Pháp; thứ duy nhất của
    # Pháp được dùng là trung bình và độ lệch chuẩn của giai đoạn train để đổi đơn vị.

    # %%
    first_seed = CFG.budget.dl_seeds[0]
    scratch_mae = training["gru"]["seeds"][str(first_seed)]["val_mae"]
    zero_shot_mae = validation_mae(restore_network(tc, pretrained[first_seed], CFG), d, val_origins, CFG)
    val_baselines = pd.read_csv(CFG.results_dir / "03_baselines_val.csv", index_col=0)["MAE"]
    zero_shot_table = pd.Series(
        {
            MODEL_LABELS["naive_24h"]: val_baselines["naive_24h"],
            MODEL_LABELS["holt_winters"]: val_baselines["holt_winters"],
            "GRU huấn luyện trước trên 8 nước, chưa thấy dữ liệu Pháp (zero-shot)": zero_shot_mae,
            MODEL_LABELS["tso"]: val_baselines["tso"],
            f"GRU huấn luyện từ đầu trên dữ liệu Pháp (bước 6, seed {first_seed})": scratch_mae,
        },
        name="MAE validation 2018 (MW)",
    )
    show_table(zero_shot_table.sort_values(ascending=False).to_frame(), "Mạng chưa từng thấy dữ liệu Pháp dự báo được đến đâu", digits=0)

    # %% [markdown]
    # Mạng chưa thấy dữ liệu Pháp đạt khoảng 2380 MW: tốt hơn naive "cùng giờ hôm qua" nhưng
    # kém Holt-Winters và rất xa mạng huấn luyện trên chính dữ liệu Pháp (571 MW). Những gì
    # học được từ các nước khác là có thật nhưng chưa đủ để dùng ngay.

    # %% [markdown]
    # ### 7.3 So sánh các chiến lược fine-tuning
    #
    # Từ cùng một mạng đã huấn luyện trước, thử bốn chiến lược, mỗi chiến lược với vài mức
    # learning rate (tính theo tỷ lệ so với learning rate dùng khi huấn luyện từ đầu). Cùng
    # seed, cùng dữ liệu Pháp 2015-2017, cùng cách early stopping trên validation 2018.

    # %%
    grid_rows, grid_curves, grid_models = [], {}, {}
    for strategy in STRATEGIES:
        for factor in CFG.budget.finetune_lr_factors:
            started = time.perf_counter()
            model, history = fine_tune(tc, strategy, factor, pretrained[first_seed], d, train_origins, val_origins, seed=first_seed, cfg=CFG)
            grid_models[(strategy, factor)] = (model, history)
            grid_rows.append(
                {
                    "strategy": strategy,
                    "lr_factor": factor,
                    "val_mae": history["best_val_mae"],
                    "best_epoch": history["best_epoch"],
                    "epochs": len(history["val_mae"]),
                    "trainable_parameters": count_trainable(model),
                    "seconds": time.perf_counter() - started,
                }
            )
            grid_curves[(strategy, factor)] = history["val_mae"]
            print(f"{STRATEGY_LABELS[strategy]:40s} lr x {factor:<4g} MAE validation = {history['best_val_mae']:6.1f} MW (epoch {history['best_epoch']}, {time.perf_counter() - started:.0f} giây)")
    grid = pd.DataFrame(grid_rows)
    save_table(grid, "07_finetune_grid", index=False)

    # %%
    grid_table = grid.pivot(index="strategy", columns="lr_factor", values="val_mae").loc[list(STRATEGIES)]
    grid_table = grid_table[sorted(grid_table.columns, reverse=True)]
    grid_table.columns = [f"lr x {factor:g}" for factor in grid_table.columns]
    grid_table["số tham số được cập nhật"] = grid.groupby("strategy")["trainable_parameters"].first()
    show_table(grid_table.rename(index=STRATEGY_LABELS), f"MAE validation 2018 (MW) theo chiến lược và learning rate, seed {first_seed}", digits=1)
    best_row = grid.loc[grid["val_mae"].idxmin()]
    best_strategy, best_factor = best_row["strategy"], float(best_row["lr_factor"])
    print(f"\nHai mốc so sánh: huấn luyện từ đầu {scratch_mae:.1f} MW | không fine-tuning (zero-shot) {zero_shot_mae:.1f} MW")
    print(f"Tốt nhất: {STRATEGY_LABELS[best_strategy]}, lr x {best_factor:g}: {best_row['val_mae']:.1f} MW ({100 * (best_row['val_mae'] / scratch_mae - 1):+.1f}% so với huấn luyện từ đầu)")

    # %%
    fig, ax = plt.subplots(figsize=(FIG_W, 3.0))
    scratch_curve = training["gru"]["seeds"][str(first_seed)]["curve"]
    ax.plot(range(1, len(scratch_curve) + 1), scratch_curve, color=MUTED, label="Huấn luyện từ đầu")
    best_per_strategy = grid.loc[grid.groupby("strategy")["val_mae"].idxmin()].set_index("strategy").loc[list(STRATEGIES)]
    for (strategy, row), color in zip(best_per_strategy.iterrows(), SERIES):
        curve = grid_curves[(strategy, row["lr_factor"])]
        ax.plot(range(1, len(curve) + 1), curve, color=color, label=f"{STRATEGY_LABELS[strategy]} (lr x {row['lr_factor']:g})")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([500, 600, 700, 800, 1000, 1200, 1500, 2000, 3000]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MAE validation, thang log (MW)")
    ax.set_title(f"Đường cong validation: huấn luyện từ đầu và fine-tuning (seed {first_seed})")
    legend_below(ax, ncol=2, y=-0.2)
    save_fig(fig, "07_finetune_curves")

    # %% [markdown]
    # Đọc bảng và hình:
    #
    # - **Tinh chỉnh toàn bộ mạng với learning rate giữ nguyên là tốt nhất**: 551 MW, thấp hơn
    #   huấn luyện từ đầu 3,5% (571 MW).
    # - **Đóng băng càng nhiều thì càng kém.** Đóng băng encoder: 562 MW. Chỉ huấn luyện lớp
    #   đầu ra (129 tham số): 1324 MW, tức đặc trưng mà encoder và decoder học từ các nước khác
    #   chưa dùng thẳng được cho Pháp.
    # - **Learning rate nhỏ hơn (x 0,3) kém hơn ở cả bốn chiến lược**, và ba trong bốn lần chạy
    #   đó có epoch tốt nhất sát trần 50 epoch: với ngân sách này, học chậm lại là học chưa xong.
    # - **Lợi ích dễ thấy nhất là điểm xuất phát.** Fine-tuning bắt đầu dưới 1000 MW, còn huấn
    #   luyện từ đầu bắt đầu trên 2000 MW. Sau 20 epoch, huấn luyện từ đầu còn ở khoảng 700 MW
    #   trong khi tinh chỉnh toàn bộ mạng đã xuống dưới 600 MW.
    #
    # Mỗi cấu hình chỉ chạy một lần, nên khoảng cách cỡ 10 MW giữa ba chiến lược đầu chưa đủ
    # để xếp hạng chúng một cách chắc chắn.

    # %% [markdown]
    # ### 7.4 Mô hình fine-tuning với nhiều seed
    #
    # Chiến lược và learning rate tốt nhất ở mục 7.3 được chạy với các seed còn lại, mỗi seed
    # xuất phát từ mạng huấn luyện trước của chính seed đó (seed đầu đã có kết quả ở mục 7.3).
    # Như ở bước 6, dự báo cuối cùng là trung bình của các seed.

    # %%
    seed_predictions, seed_runs = [], {}
    for seed in CFG.budget.dl_seeds:
        if seed == first_seed:
            model, history = grid_models[(best_strategy, best_factor)]
        else:
            model, history = fine_tune(tc, best_strategy, best_factor, pretrained[seed], d, train_origins, val_origins, seed=seed, cfg=CFG)
        prediction = predict_network(model, d, val_origins, CFG)
        seed_predictions.append(prediction)
        save_predictions(network_frame(f"{TRANSFER_MODEL}_s{seed}", prediction, d, val_origins, data), "val", CFG, subdir="seeds")
        save_network(model, replace(tc, lr=tc.lr * best_factor), f"{TRANSFER_MODEL}_s{seed}")
        seed_runs[str(seed)] = {
            "pretrain_lr": pretrain_runs[seed]["lr"],
            "pretrain_val_mae_normalized": pretrain_runs[seed]["val_mae_normalized"],
            "best_epoch": history["best_epoch"],
            "lr": history["lr"][: history["best_epoch"]],
            "val_mae": history["best_val_mae"],
        }
    save_predictions(network_frame(TRANSFER_MODEL, np.mean(seed_predictions, axis=0), d, val_origins, data), "val")
    seed_maes = [run["val_mae"] for run in seed_runs.values()]
    transfer = {
        "config": asdict(tc),
        "strategy": best_strategy,
        "lr_factor": best_factor,
        "zero_shot_val_mae": zero_shot_mae,
        "seeds": seed_runs,
        "val_mae_mean": float(np.mean(seed_maes)),
        "val_mae_std": float(np.std(seed_maes)),
    }
    save_json(transfer, "07_transfer_training")

    compare = pd.DataFrame(
        {
            "MAE từng seed: trung bình": {"gru": training["gru"]["val_mae_mean"], TRANSFER_MODEL: transfer["val_mae_mean"]},
            "MAE từng seed: độ lệch chuẩn": {"gru": training["gru"]["val_mae_std"], TRANSFER_MODEL: transfer["val_mae_std"]},
            "MAE khi trung bình các seed": {name: score(load_predictions("val", CFG, [name]))["MAE"] for name in ("gru", TRANSFER_MODEL)},
            "epoch tốt nhất (từng seed)": {
                "gru": ", ".join(str(run["best_epoch"]) for run in training["gru"]["seeds"].values()),
                TRANSFER_MODEL: ", ".join(str(run["best_epoch"]) for run in seed_runs.values()),
            },
        }
    )
    show_table(compare.rename(index={"gru": "GRU huấn luyện từ đầu", TRANSFER_MODEL: f"GRU fine-tuning ({STRATEGY_LABELS[best_strategy].lower()})"}), f"Validation (2018), {len(CFG.budget.dl_seeds)} seed", digits=1)
    save_table(compare, "07_transfer_seeds")

    # %% [markdown]
    # Fine-tuning ổn định hơn huấn luyện từ đầu: ba seed đạt 541-566 MW (độ lệch chuẩn 10 MW),
    # còn GRU huấn luyện từ đầu có một seed dừng sớm ở 693 MW (độ lệch chuẩn 57 MW, xem mục
    # 6.4). Kể cả khi chỉ so với hai seed tốt của GRU huấn luyện từ đầu (571 và 572 MW), mỗi
    # lần chạy fine-tuning vẫn thấp hơn khoảng 3%. Khi lấy trung bình ba seed: 534 so với 582 MW.
    #
    # Cần đọc khoảng cách này cho đúng. Một phần đến từ kiến thức học được ở các nước khác.
    # Một phần đến từ việc fine-tuning hội tụ nhanh hơn trong cùng ngân sách 50 epoch: epoch
    # tốt nhất của nó là 20-30, so với 46-48 của hai seed huấn luyện từ đầu. Bài không tách
    # riêng được hai phần đó; muốn tách phải cho mạng huấn luyện từ đầu chạy lâu hơn hẳn.

    # %% [markdown]
    # ### 7.5 Khi nước đích có ít dữ liệu
    #
    # Giả sử Pháp chỉ có vài tháng số liệu ngay trước năm 2018 (ví dụ một lưới điện mới lắp
    # công tơ). So hai cách trên cùng lượng dữ liệu đó: huấn luyện từ đầu và fine-tuning từ
    # mạng đã huấn luyện trước. Thống kê chuẩn hóa của Pháp cũng chỉ tính trên phần dữ liệu
    # đang có. Để hai cách được huấn luyện với cùng số bước cập nhật như khi có đủ dữ liệu,
    # các mẫu hiện có được lặp lại cho đủ số mẫu của một epoch đầy đủ.
    #
    # Lưu ý: cả hai cách vẫn dùng trọn năm 2018 để early stopping. Trong tình huống thật sẽ
    # không có một năm validation, nên các con số dưới đây lạc quan cho cả hai phía như nhau.

    # %%
    low_rows = []
    for months in CFG.budget.low_data_months:
        fit_start = CFG.val_start - pd.DateOffset(months=months)
        d_small = make_dl_data(data, CFG.val_start, CFG, fit_start=fit_start)
        available = training_origins(d_small, CFG.val_start, CFG, fit_start=fit_start)
        repeated = repeat_to(available, len(train_origins))
        _, scratch_history = train_network(tc, d_small, repeated, val_origins, seed=first_seed, cfg=CFG)
        _, tuned_history = fine_tune(tc, best_strategy, best_factor, pretrained[first_seed], d_small, repeated, val_origins, seed=first_seed, cfg=CFG)
        window = data[(data.index >= fit_start) & (data.index < CFG.val_start)]
        low_rows.append(
            {
                "số tháng dữ liệu Pháp": months,
                "số mẫu huấn luyện": len(available),
                "phụ tải TB của phần dữ liệu (GW)": window["load"].mean() / 1000,
                "nhiệt độ TB của phần dữ liệu (°C)": window["temp"].mean(),
                "Huấn luyện từ đầu": scratch_history["best_val_mae"],
                "Fine-tuning": tuned_history["best_val_mae"],
                "Không fine-tuning (zero-shot)": validation_mae(restore_network(tc, pretrained[first_seed], CFG), d_small, val_origins, CFG),
            }
        )
        print(f"{months:2d} tháng: từ đầu {low_rows[-1]['Huấn luyện từ đầu']:7.1f} MW | fine-tuning {low_rows[-1]['Fine-tuning']:7.1f} MW | zero-shot {low_rows[-1]['Không fine-tuning (zero-shot)']:7.1f} MW")
    # Mức đầy đủ (toàn bộ giai đoạn train) không cần chạy lại: lấy từ bước 6 và mục 7.3.
    full_months = round((CFG.val_start - CFG.data_start) / pd.Timedelta(days=365.25) * 12)
    window = data[data.index < CFG.val_start]
    low_rows.append(
        {
            "số tháng dữ liệu Pháp": full_months,
            "số mẫu huấn luyện": len(train_origins),
            "phụ tải TB của phần dữ liệu (GW)": window["load"].mean() / 1000,
            "nhiệt độ TB của phần dữ liệu (°C)": window["temp"].mean(),
            "Huấn luyện từ đầu": scratch_mae,
            "Fine-tuning": grid_models[(best_strategy, best_factor)][1]["best_val_mae"],
            "Không fine-tuning (zero-shot)": zero_shot_mae,
        }
    )
    low_data = pd.DataFrame(low_rows).set_index("số tháng dữ liệu Pháp")
    low_data["fine-tuning so với từ đầu (%)"] = 100 * (low_data["Fine-tuning"] / low_data["Huấn luyện từ đầu"] - 1)
    show_table(low_data, f"MAE validation 2018 (MW) theo lượng dữ liệu Pháp, seed {first_seed}", digits=1)
    save_table(low_data, "07_low_data")

    # %%
    fig, ax = plt.subplots(figsize=(FIG_W, 3.0))
    for column, color in (("Huấn luyện từ đầu", BLUE), ("Fine-tuning", ORANGE), ("Không fine-tuning (zero-shot)", AQUA)):
        ax.plot(low_data.index, low_data[column], color=color, marker="o", markersize=4, label=column)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(list(low_data.index), [str(m) for m in low_data.index])
    ax.minorticks_off()
    ax.yaxis.set_major_locator(FixedLocator([500, 700, 1000, 1500, 2000, 3000, 5000, 8000]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Số tháng dữ liệu Pháp dùng để huấn luyện (thang log)")
    ax.set_ylabel("MAE validation, thang log (MW)")
    ax.set_title("Sai số trên validation theo lượng dữ liệu của nước đích")
    legend_below(ax, ncol=3, y=-0.2)
    save_fig(fig, "07_low_data")

    # %% [markdown]
    # Ba điều rút ra:
    #
    # - **Càng ít dữ liệu của nước đích, huấn luyện trước càng có giá trị**, trong khoảng từ 3
    #   tháng trở lên: fine-tuning giảm sai số 28% khi có 3 tháng, 7% khi có 12 tháng và 3,5%
    #   khi có đủ 36 tháng.
    # - **Với 1 tháng thì cả hai cách đều hỏng** (4523 và 5571 MW, kém cả naive), và fine-tuning
    #   còn kém hơn. Hai cột giữa của bảng cho thấy nguyên nhân: tháng duy nhất đó là tháng 12,
    #   phụ tải trung bình 68 GW và nhiệt độ 4 °C, trong khi trung bình của cả ba năm là 54 GW
    #   và 11,5 °C. Thống kê chuẩn hóa tính từ một tháng mùa đông lệch hẳn so với cả năm, và
    #   mạng chưa từng thấy thời tiết ấm. Huấn luyện trước không bù được việc dữ liệu của nước
    #   đích không đại diện cho các mùa; bài không thử cách khắc phục.
    # - **Không fine-tuning luôn kém nhất**, kể cả khi thống kê chuẩn hóa của Pháp được tính
    #   trên đủ ba năm.

    # %% [markdown]
    # ### 7.6 So với mọi mô hình khác trên validation
    #
    # Mô hình fine-tuning (trung bình các seed) được thêm vào bảng validation chung. Bảng này
    # quyết định thành phần của ensemble ở bước đánh giá: mô hình Classic ML tốt nhất và mạng
    # nơ-ron tốt nhất, trong đó mạng fine-tuning được xét ngang hàng với ba mạng của bước 6.
    # Ở lần chạy này đó là XGBoost (633 MW) và GRU fine-tuning (534 MW).

    # %%
    scale = load_json("03_baseline_params")["mase_scale"]
    val_scores = score_table(load_predictions("val", CFG, ["naive_24h", "naive_168h", "holt_winters", "tso", "ridge", "rf", "xgb", "lgbm", *DL_MODELS, TRANSFER_MODEL]), scale)
    show_table(val_scores.rename(index=MODEL_LABELS), "Validation (2018): mọi mô hình")
    save_table(val_scores, "07_all_val")
