"""Bước 6 - Deep Learning bằng PyTorch.

Mạng nhận hai khối đầu vào và trả về 24 giá trị phụ tải của ngày kế tiếp:

- **quá khứ**: 168 giờ gần nhất trước gốc dự báo (phụ tải, nhiệt độ, lịch);
- **tương lai đã biết**: lịch và thời tiết của 24 giờ đích.

Ba kiến trúc: MLP (mốc đơn giản), GRU (mạng hồi quy dạng encoder-decoder) và TCN
(tích chập nhân quả giãn). Các kỹ thuật huấn luyện: chuẩn hóa chỉ dựa trên tập train,
AdamW, giảm learning rate khi chững, early stopping, cắt gradient, dropout, học phần
hiệu chỉnh so với dự báo naive, và chạy nhiều seed.
"""

import copy
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import optuna
import pandas as pd
import torch
from torch import nn

from src.backtest import MODEL_LABELS, forecast_frame, load_predictions, save_predictions
from src.config import CFG, Config
from src.data import load_processed
from src.features import calendar_features, holiday_features, weather_features
from src.metrics import score, score_table
from src.plots import AQUA, BLUE, FIG_W, ORANGE, load_json, plt, save_fig, save_json, save_table, show_table

optuna.logging.set_verbosity(optuna.logging.WARNING)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DL_MODELS = ["mlp", "gru", "tcn"]

# %% Chuẩn bị dữ liệu dạng tensor

PAST_CHANNELS = ["load", "temp", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_offday"]
FUTURE_CHANNELS = ["temp", "temp_ewm", "rad_total", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos", "is_offday", "is_holiday", "is_bridge", "is_year_end"]
SCALED_CHANNELS = ["load", "temp", "temp_ewm", "rad_total"]


def channel_table(data: pd.DataFrame, cfg: Config = CFG) -> pd.DataFrame:
    """Bảng theo giờ chứa mọi kênh đầu vào của mạng (chưa chuẩn hóa)."""
    times = data.index
    calendar, holiday, weather = calendar_features(times, cfg), holiday_features(times, cfg), weather_features(data, cfg)
    table = pd.DataFrame({"load": data["load"], "temp": data["temp"], "temp_ewm": weather["temp_ewm"], "rad_total": weather["rad_total"]}, index=times)
    for column in ("hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"):
        table[column] = calendar[column]
    for column in ("is_offday", "is_holiday", "is_bridge", "is_year_end"):
        table[column] = holiday[column]
    return table


@dataclass
class DLData:
    """Dữ liệu đã chuẩn hóa, nằm sẵn trên thiết bị tính toán (GPU nếu có)."""

    past: torch.Tensor  # (số giờ, số kênh quá khứ)
    future: torch.Tensor  # (số giờ, số kênh tương lai)
    load: torch.Tensor  # (số giờ,) phụ tải đã chuẩn hóa: đích cần dự báo
    valid: torch.Tensor  # (số giờ,) 1 nếu phụ tải là số đo gốc, 0 nếu là giá trị được điền
    load_mean: float
    load_std: float
    times: pd.DatetimeIndex


def make_dl_data(data: pd.DataFrame, fit_end: pd.Timestamp, cfg: Config = CFG, device: torch.device = DEVICE, fit_start: pd.Timestamp | None = None) -> DLData:
    """Chuẩn hóa và chuyển dữ liệu thành tensor.

    Trung bình và độ lệch chuẩn dùng để chuẩn hóa CHỈ được tính trên các giờ trước
    ``fit_end`` (giai đoạn huấn luyện). Nếu tính trên toàn bộ dữ liệu, thống kê của
    giai đoạn đánh giá sẽ lọt vào quá trình huấn luyện. ``fit_start`` (tùy chọn) giới
    hạn thêm đầu kia, dùng khi mô phỏng tình huống chỉ có ít dữ liệu.
    """
    table = channel_table(data, cfg)
    fit = table[(table.index < fit_end) & (table.index >= (fit_start if fit_start is not None else table.index[0]))]
    stats = {c: (float(fit[c].mean()), float(fit[c].std())) for c in SCALED_CHANNELS}
    for column, (mean, std) in stats.items():
        table[column] = (table[column] - mean) / std

    def to_tensor(columns) -> torch.Tensor:
        return torch.tensor(table[columns].to_numpy(dtype=np.float32), device=device)

    return DLData(
        past=to_tensor(PAST_CHANNELS),
        future=to_tensor(FUTURE_CHANNELS),
        load=to_tensor("load"),
        valid=torch.tensor((~data["is_imputed"]).to_numpy(dtype=np.float32), device=device),
        load_mean=stats["load"][0],
        load_std=stats["load"][1],
        times=data.index,
    )


def training_origins(d: DLData, fit_end: pd.Timestamp, cfg: Config = CFG, fit_start: pd.Timestamp | None = None) -> np.ndarray:
    """Vị trí các gốc dự báo dùng để huấn luyện: MỌI giờ có đủ 168 giờ quá khứ và 24 giờ đích nằm trước ``fit_end``.

    Bài toán chỉ đánh giá ở gốc 23:00 UTC (mỗi năm 365 mẫu), quá ít để huấn luyện mạng.
    Trượt gốc dự báo qua từng giờ cho số mẫu gấp 24 lần; mạng biết đang ở giờ nào nhờ các kênh lịch.
    Nếu có ``fit_start``, cả cửa sổ quá khứ cũng phải nằm từ mốc đó trở đi.
    """
    first = 0 if fit_start is None else int(d.times.searchsorted(fit_start))
    end = int(d.times.searchsorted(fit_end))
    return np.arange(first + cfg.dl_lookback, end - cfg.horizon + 1)


def daily_origins(d: DLData, start: pd.Timestamp, end: pd.Timestamp, cfg: Config = CFG) -> np.ndarray:
    """Vị trí các gốc dự báo dùng để đánh giá: mốc 23:00 UTC mỗi ngày trong ``[start, end)``."""
    is_origin = (d.times.hour == cfg.origin_hour_utc) & (d.times >= start) & (d.times < end)
    return np.flatnonzero(is_origin)


def get_batch(d: DLData, origins: torch.Tensor, cfg: Config = CFG):
    """Cắt cửa sổ cho một lô gốc dự báo; trả về ``(quá khứ, tương lai, đích, cờ hợp lệ)``.

    Quá khứ là các giờ ``[t0-168, t0)``, tương lai và đích là các giờ ``[t0, t0+24)``:
    cửa sổ quá khứ dừng ngay trước gốc dự báo nên phụ tải của ngày đích không lọt vào đầu vào.
    """
    past_index = origins[:, None] + torch.arange(-cfg.dl_lookback, 0, device=origins.device)[None, :]
    future_index = origins[:, None] + torch.arange(0, cfg.horizon, device=origins.device)[None, :]
    return d.past[past_index], d.future[future_index], d.load[future_index], d.valid[future_index]


# %% Ba kiến trúc mạng


class MLPForecaster(nn.Module):
    """Mạng truyền thẳng: duỗi phẳng toàn bộ đầu vào rồi qua vài lớp ẩn. Không có khái niệm thứ tự thời gian."""

    def __init__(self, n_past: int, n_future: int, lookback: int, horizon: int, hidden: int, layers: int, dropout: float, residual: bool):
        super().__init__()
        self.horizon, self.residual = horizon, residual
        blocks, width = [], lookback * n_past + horizon * n_future
        for _ in range(layers):
            blocks += [nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout)]
            width = hidden
        self.net = nn.Sequential(*blocks, nn.Linear(width, horizon))

    def forward(self, past: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        output = self.net(torch.cat([past.flatten(1), future.flatten(1)], dim=1))
        return output + past[:, -self.horizon :, 0] if self.residual else output


class StackedGRU(nn.Module):
    """Nhiều tầng GRU xếp chồng, có dropout giữa các tầng.

    Tự xếp từng tầng thay vì dùng ``nn.GRU(num_layers=..., dropout=...)``: lớp dropout dựng
    sẵn của cuDNN cho mạng hồi quy làm tiến trình Python bị lỗi lúc thoát trên Windows.
    Trả về ``(chuỗi đầu ra của tầng cuối, trạng thái cuối của từng tầng)``.
    """

    def __init__(self, n_in: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.cells = nn.ModuleList(nn.GRU(n_in if level == 0 else hidden, hidden, batch_first=True) for level in range(layers))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, states: list[torch.Tensor] | None = None) -> tuple[torch.Tensor, list[torch.Tensor]]:
        finals = []
        for level, cell in enumerate(self.cells):
            x, state = cell(x, None if states is None else states[level])
            finals.append(state)
            if level < len(self.cells) - 1:
                x = self.dropout(x)
        return x, finals


class GRUForecaster(nn.Module):
    """Encoder-decoder hồi quy: encoder đọc 168 giờ quá khứ thành một trạng thái ẩn; decoder
    xuất phát từ trạng thái đó, đọc lần lượt lịch và thời tiết của 24 giờ đích và cho ra dự báo từng giờ."""

    def __init__(self, n_past: int, n_future: int, lookback: int, horizon: int, hidden: int, layers: int, dropout: float, residual: bool):
        super().__init__()
        self.horizon, self.residual = horizon, residual
        self.encoder = StackedGRU(n_past, hidden, layers, dropout)
        self.decoder = StackedGRU(n_future, hidden, layers, dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, past: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        _, states = self.encoder(past)
        decoded, _ = self.decoder(future, states)
        output = self.head(decoded).squeeze(-1)
        return output + past[:, -self.horizon :, 0] if self.residual else output


class CausalBlock(nn.Module):
    """Một khối của TCN: hai lớp tích chập nhân quả giãn, có kết nối tắt.

    "Nhân quả": đầu ra tại giờ t chỉ nhìn các giờ không muộn hơn t (đệm bên trái rồi cắt
    phần thừa bên phải). "Giãn": bỏ cách ``dilation`` giờ giữa các điểm nhìn, nhờ đó xếp
    chồng vài khối là bao được cả tuần.
    """

    def __init__(self, n_in: int, n_out: int, dilation: int, dropout: float, kernel: int = 3):
        super().__init__()
        self.trim = (kernel - 1) * dilation
        self.conv1 = nn.Conv1d(n_in, n_out, kernel, padding=self.trim, dilation=dilation)
        self.conv2 = nn.Conv1d(n_out, n_out, kernel, padding=self.trim, dilation=dilation)
        self.shortcut = nn.Conv1d(n_in, n_out, 1) if n_in != n_out else nn.Identity()
        self.activation, self.dropout = nn.ReLU(), nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dropout(self.activation(self.conv1(x)[..., : -self.trim]))
        y = self.dropout(self.activation(self.conv2(y)[..., : -self.trim]))
        return self.activation(y + self.shortcut(x))


class TCNForecaster(nn.Module):
    """Temporal Convolutional Network: chồng các khối tích chập nhân quả với độ giãn 1, 2, 4, ...

    Với 6 khối và kernel 3, giờ cuối cùng của chuỗi nhìn được 253 giờ về trước, đủ bao 168
    giờ đầu vào. Đặc trưng tại giờ cuối được ghép với lịch và thời tiết của từng giờ đích
    rồi qua một lớp ẩn để ra dự báo.
    """

    def __init__(self, n_past: int, n_future: int, lookback: int, horizon: int, hidden: int, layers: int, dropout: float, residual: bool):
        super().__init__()
        self.horizon, self.residual = horizon, residual
        blocks = [CausalBlock(n_past if level == 0 else hidden, hidden, 2**level, dropout) for level in range(layers)]
        self.encoder = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Linear(hidden + n_future, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, past: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        context = self.encoder(past.transpose(1, 2))[..., -1]
        context = context[:, None, :].expand(-1, self.horizon, -1)
        output = self.head(torch.cat([context, future], dim=-1)).squeeze(-1)
        return output + past[:, -self.horizon :, 0] if self.residual else output


# %% Cấu hình và vòng lặp huấn luyện


@dataclass
class TrainConfig:
    """Kiến trúc và siêu tham số huấn luyện của một mạng."""

    model: str = "gru"
    hidden: int = 128
    layers: int = 1
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    loss: str = "mae"  # mae | mse | huber
    schedule: str = "plateau"  # plateau: giảm lr khi validation chững | constant: giữ nguyên
    residual: bool = True  # học phần hiệu chỉnh so với "cùng giờ hôm qua"
    grad_clip: float = 1.0  # chuẩn tối đa của gradient; 0 nghĩa là không cắt


def make_network(tc: TrainConfig, cfg: Config = CFG) -> nn.Module:
    architectures = {"mlp": MLPForecaster, "gru": GRUForecaster, "tcn": TCNForecaster}
    return architectures[tc.model](len(PAST_CHANNELS), len(FUTURE_CHANNELS), cfg.dl_lookback, cfg.horizon, tc.hidden, tc.layers, tc.dropout, tc.residual)


def set_seed(seed: int) -> None:
    """Cố định mọi nguồn ngẫu nhiên để một lần huấn luyện có thể lặp lại."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def elementwise_loss(name: str, error: torch.Tensor) -> torch.Tensor:
    """Hàm mất mát tính trên từng phần tử (trong đơn vị đã chuẩn hóa)."""
    if name == "mae":
        return error.abs()
    if name == "mse":
        return error**2
    if name == "huber":  # bậc hai với sai số nhỏ, tuyến tính với sai số lớn
        delta = 0.1
        return torch.where(error.abs() <= delta, 0.5 * error**2, delta * (error.abs() - 0.5 * delta))
    raise ValueError(name)


@torch.no_grad()
def predict_network(model: nn.Module, d: DLData, origins: np.ndarray, cfg: Config = CFG) -> np.ndarray:
    """Dự báo cho các gốc ``origins``; trả về mảng (số gốc, 24) theo đơn vị MW."""
    model.eval()
    outputs = []
    for chunk in torch.as_tensor(origins, device=d.load.device).split(1024):
        past, future, _, _ = get_batch(d, chunk, cfg)
        outputs.append(model(past, future))
    return (torch.cat(outputs) * d.load_std + d.load_mean).cpu().numpy()


@torch.no_grad()
def validation_mae(model: nn.Module, d: DLData, origins: np.ndarray, cfg: Config = CFG) -> float:
    """MAE (MW) trên các gốc ``origins``, bỏ qua giờ đích là giá trị được điền."""
    prediction = predict_network(model, d, origins, cfg)
    index = torch.as_tensor(origins, device=d.load.device)[:, None] + torch.arange(cfg.horizon, device=d.load.device)[None, :]
    truth = (d.load[index] * d.load_std + d.load_mean).cpu().numpy()
    valid = d.valid[index].cpu().numpy() > 0
    return float(np.abs(prediction - truth)[valid].mean())


def parameter_groups(model: nn.Module, lr: float, trainable: tuple[str, ...] | None = None, lr_scale: dict[str, float] | None = None) -> tuple[list[dict], list[float]]:
    """Chia tham số của mạng thành các nhóm cho bộ tối ưu; trả về ``(các nhóm, hệ số learning rate của từng nhóm)``.

    Mặc định mọi tham số nằm chung một nhóm. Hai tùy chọn dùng khi fine-tuning, tính theo
    tên khối cấp cao nhất của mạng (với GRU là ``encoder``, ``decoder``, ``head``):

    - ``trainable``: chỉ các khối này được cập nhật; khối khác bị đóng băng;
    - ``lr_scale``: learning rate của một khối bằng ``lr`` nhân hệ số của khối đó.
    """
    by_scale: dict[float, list[nn.Parameter]] = {}
    for name, parameter in model.named_parameters():
        block = name.split(".")[0]
        if trainable is not None and block not in trainable:
            parameter.requires_grad_(False)  # đóng băng: không tính gradient, không cập nhật
            continue
        by_scale.setdefault((lr_scale or {}).get(block, 1.0), []).append(parameter)
    scales = list(by_scale)
    return [{"params": by_scale[scale], "lr": lr * scale} for scale in scales], scales


def train_network(
    tc: TrainConfig,
    d: DLData,
    train_origins: np.ndarray,
    val_origins: np.ndarray | None = None,
    *,
    seed: int,
    cfg: Config = CFG,
    max_epochs: int | None = None,
    patience: int | None = None,
    replay_lr: list[float] | None = None,
    trial: optuna.Trial | None = None,
    init_state: dict | None = None,
    trainable: tuple[str, ...] | None = None,
    lr_scale: dict[str, float] | None = None,
) -> tuple[nn.Module, dict]:
    """Huấn luyện một mạng. Có hai chế độ.

    **Có tập validation** (``val_origins``): sau mỗi epoch đo MAE trên validation; giảm
    learning rate một nửa nếu 3 epoch liền không cải thiện; dừng hẳn nếu ``patience``
    epoch liền không cải thiện (early stopping) và trả về trọng số của epoch tốt nhất.

    **Huấn luyện lại không có validation** (``replay_lr``): chạy đúng số epoch và đúng
    dãy learning rate đã ghi lại từ một lần huấn luyện có validation. Dùng khi gộp
    train và validation để huấn luyện mô hình cuối cùng, lúc đó không còn dữ liệu để
    quyết định dừng.

    Ba tham số cuối dành cho fine-tuning (bước 7): ``init_state`` là trọng số đã huấn
    luyện trước để xuất phát thay vì khởi tạo ngẫu nhiên; ``trainable`` và ``lr_scale``
    xem ``parameter_groups``.

    Trả về ``(mạng, lịch sử)``; lịch sử gồm mất mát, MAE validation và learning rate của từng epoch.
    """
    set_seed(seed)
    device = d.load.device
    model = make_network(tc, cfg).to(device)
    if init_state is not None:
        model.load_state_dict(init_state)
    groups, scales = parameter_groups(model, tc.lr, trainable, lr_scale)
    optimizer = torch.optim.AdamW(groups, lr=tc.lr, weight_decay=tc.weight_decay)
    use_plateau = tc.schedule == "plateau" and replay_lr is None
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3) if use_plateau else None
    n_epochs = len(replay_lr) if replay_lr is not None else (max_epochs or cfg.budget.dl_max_epochs)
    patience = patience or cfg.budget.dl_patience
    generator = torch.Generator().manual_seed(seed)
    origins = torch.as_tensor(train_origins, device=device)

    history = {"train_loss": [], "val_mae": [], "lr": [], "best_epoch": 0}
    best_mae, best_state = float("inf"), None
    for epoch in range(n_epochs):
        if replay_lr is not None:
            for group, scale in zip(optimizer.param_groups, scales):
                group["lr"] = replay_lr[epoch] * scale
        history["lr"].append(optimizer.param_groups[0]["lr"] / scales[0])  # learning rate gốc, chưa nhân hệ số của khối

        model.train()
        total, count = 0.0, 0
        for batch in origins[torch.randperm(len(origins), generator=generator).to(device)].split(cfg.dl_batch_size):
            past, future, target, valid = get_batch(d, batch, cfg)
            loss = (elementwise_loss(tc.loss, model(past, future) - target) * valid).sum() / valid.sum().clamp(min=1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if tc.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            optimizer.step()
            total, count = total + loss.item() * len(batch), count + len(batch)
        history["train_loss"].append(total / count)

        if val_origins is None:
            continue
        val_mae = validation_mae(model, d, val_origins, cfg)
        history["val_mae"].append(val_mae)
        if scheduler is not None:
            scheduler.step(val_mae)
        if val_mae < best_mae:
            best_mae, best_state, history["best_epoch"] = val_mae, copy.deepcopy(model.state_dict()), epoch + 1
        if trial is not None:
            trial.report(val_mae, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if epoch + 1 - history["best_epoch"] >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_val_mae"] = best_mae if val_origins is not None else None
    return model, history


# %% Tìm siêu tham số và đóng gói dự báo


def suggest_train_config(name: str, trial: optuna.Trial) -> TrainConfig:
    """Không gian tìm kiếm của từng kiến trúc.

    Ngoài kích thước mạng và các hệ số huấn luyện, không gian còn chứa lựa chọn "học phần
    hiệu chỉnh so với cùng giờ hôm qua hay dự báo trực tiếp" (``residual``): bảng thử từng
    kỹ thuật ở mục 6.2 cho thấy lựa chọn này ảnh hưởng rõ đến sai số trên validation.
    """
    sizes = {"mlp": [256, 512, 1024], "gru": [64, 128, 192], "tcn": [32, 64, 96]}[name]
    if name == "mlp":
        layers = trial.suggest_int("layers", 2, 3)
    elif name == "gru":
        layers = trial.suggest_int("layers", 1, 2)
    else:
        layers = 6  # TCN: cố định 6 khối để tầm nhìn (253 giờ) bao trọn 168 giờ đầu vào
    return TrainConfig(
        model=name,
        hidden=trial.suggest_categorical("hidden", sizes),
        layers=layers,
        dropout=trial.suggest_float("dropout", 0.0, 0.3),
        lr=trial.suggest_float("lr", 3e-4, 3e-3, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        residual=trial.suggest_categorical("residual", [True, False]),
    )


def base_trial(name: str, residual: bool) -> dict:
    """Cấu hình cơ sở của một kiến trúc, viết dưới dạng tham số của không gian tìm kiếm.

    Với GRU đây chính là cấu hình cơ sở của bảng thử kỹ thuật ở mục 6.2.
    """
    params = {"hidden": {"mlp": 512, "gru": 128, "tcn": 64}[name], "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4, "residual": residual}
    if name != "tcn":
        params["layers"] = {"mlp": 2, "gru": 1}[name]
    return params


def tune_network(name: str, d: DLData, train_origins: np.ndarray, val_origins: np.ndarray, n_trials: int, cfg: Config = CFG) -> optuna.Study:
    """Tìm siêu tham số của một kiến trúc bằng TPE; lần thử kém bị cắt sớm ngay giữa quá trình huấn luyện.

    Ngân sách chỉ khoảng mười lần thử cho mỗi kiến trúc, nên cuộc tìm kiếm được tổ chức để
    không thể cho kết quả kém hơn điểm xuất phát:

    - hai lần thử đầu là cấu hình cơ sở, một có và một không "học phần hiệu chỉnh"; hai lần
      này luôn được huấn luyện trọn vẹn;
    - hai lần tiếp theo lấy ngẫu nhiên, các lần còn lại do TPE đề xuất;
    - lần thử chỉ bị cắt sớm sau ít nhất 10 epoch. Mạng dự báo trực tiếp khởi đầu chậm hơn
      mạng học phần hiệu chỉnh nhưng về sau có thể tốt hơn; cắt quá sớm sẽ loại oan nó.

    Mỗi kiến trúc dùng một dãy ngẫu nhiên riêng (seed cộng thêm số thứ tự của kiến trúc).
    """

    def objective(trial: optuna.Trial) -> float:
        tc = suggest_train_config(name, trial)
        trial.set_user_attr("config", asdict(tc))
        _, history = train_network(tc, d, train_origins, val_origins, seed=cfg.seed, cfg=cfg, trial=trial)
        return history["best_val_mae"]

    sampler = optuna.samplers.TPESampler(seed=cfg.seed + DL_MODELS.index(name), n_startup_trials=4)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=10)
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    for residual in (True, False):
        study.enqueue_trial(base_trial(name, residual))
    study.optimize(objective, n_trials=n_trials)
    return study


def network_frame(name: str, prediction: np.ndarray, d: DLData, origins: np.ndarray, data: pd.DataFrame, cfg: Config = CFG) -> pd.DataFrame:
    """Chuyển mảng dự báo (số gốc, 24) thành bảng dự báo chuẩn."""
    positions = (origins[:, None] + np.arange(cfg.horizon)[None, :]).ravel()
    return forecast_frame(name, d.times[positions], prediction.ravel(), data, cfg)


def save_network(model: nn.Module, tc: TrainConfig, name: str, cfg: Config = CFG) -> None:
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": asdict(tc)}, cfg.models_dir / f"{name}.pt")


def restore_network(tc: TrainConfig, state: dict, cfg: Config = CFG, device: torch.device = DEVICE) -> nn.Module:
    """Dựng mạng theo cấu hình ``tc`` rồi nạp bộ trọng số ``state``; trả về mạng ở chế độ đánh giá."""
    model = make_network(tc, cfg).to(device)
    model.load_state_dict(state)
    return model.eval()


def load_network(name: str, cfg: Config = CFG, device: torch.device = DEVICE) -> tuple[nn.Module, TrainConfig]:
    saved = torch.load(cfg.models_dir / f"{name}.pt", map_location=device)
    tc = TrainConfig(**saved["config"])
    return restore_network(tc, saved["state_dict"], cfg, device), tc


if __name__ == "__main__":
    # %% [markdown]
    # ### 6.1 Dữ liệu cho mạng
    #
    # Thống kê chuẩn hóa chỉ tính trên 2015-2017. Mẫu huấn luyện lấy ở mọi giờ; mẫu
    # validation chỉ lấy ở gốc 23:00 UTC, đúng như cách bài toán được đánh giá.

    # %%
    data = load_processed(CFG)
    d = make_dl_data(data, CFG.val_start, CFG)
    train_origins = training_origins(d, CFG.val_start, CFG)
    val_origins = daily_origins(d, CFG.val_start, CFG.test_start, CFG)
    past, future, target, _ = get_batch(d, torch.as_tensor(val_origins[:4], device=d.load.device), CFG)
    print(f"Thiết bị: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'})")
    print(f"Mẫu huấn luyện: {len(train_origins)} | mẫu validation: {len(val_origins)}")
    print(f"Một lô 4 mẫu: quá khứ {tuple(past.shape)}, tương lai {tuple(future.shape)}, đích {tuple(target.shape)}")

    # %% [markdown]
    # ### 6.2 Từng kỹ thuật huấn luyện đóng góp bao nhiêu
    #
    # Lấy GRU với cấu hình cơ sở, mỗi lần chỉ đổi một kỹ thuật, cùng seed, rồi so MAE trên
    # validation. Cách này cho thấy kỹ thuật nào thật sự cần cho bài toán này.

    # %%
    base = TrainConfig(model="gru")
    variants = {
        "Cơ sở: MAE, giảm lr khi chững, học phần hiệu chỉnh, cắt gradient": base,
        "Đổi hàm mất mát sang MSE": TrainConfig(model="gru", loss="mse"),
        "Đổi hàm mất mát sang Huber": TrainConfig(model="gru", loss="huber"),
        "Giữ learning rate cố định": TrainConfig(model="gru", schedule="constant"),
        "Dự báo trực tiếp, không học phần hiệu chỉnh": TrainConfig(model="gru", residual=False),
        "Không cắt gradient": TrainConfig(model="gru", grad_clip=0.0),
        "Không dropout": TrainConfig(model="gru", dropout=0.0),
    }
    rows = []
    for label, tc in variants.items():
        started = time.perf_counter()
        _, history = train_network(tc, d, train_origins, val_origins, seed=CFG.seed, cfg=CFG)
        rows.append({"biến thể": label, "MAE validation (MW)": history["best_val_mae"], "epoch tốt nhất": history["best_epoch"], "số epoch đã chạy": len(history["val_mae"]), "giây": time.perf_counter() - started})
    technique_table = pd.DataFrame(rows).set_index("biến thể")
    show_table(technique_table, "Ảnh hưởng của từng kỹ thuật huấn luyện (GRU, seed 42)", digits=1)
    save_table(technique_table, "06_dl_techniques")

    # %% [markdown]
    # Cách đọc bảng: mỗi dòng chỉ là một lần huấn luyện. Hai lần huấn luyện cùng cấu hình
    # nhưng khác seed thường lệch nhau cỡ 5-10 MW, có khi hơn nhiều (xem mục 6.4), nên chỉ
    # những chênh lệch lớn hơn hẳn mức đó mới đáng kể.
    #
    # - **Dự báo trực tiếp tốt hơn học phần hiệu chỉnh** khoảng 37 MW (624 so với 661 MW). Đây
    #   là chênh lệch lớn nhất của bảng và ngược với dự đoán ban đầu, rằng cho mạng một mốc
    #   "cùng giờ hôm qua" sẽ dễ học hơn. Bài không tìm hiểu thêm nguyên nhân.
    # - **Giảm learning rate khi chững** có tác dụng rõ: giữ learning rate cố định làm sai số
    #   tăng khoảng 30 MW.
    # - **Hàm mất mát, cắt gradient và dropout** tạo chênh lệch không quá 11 MW, nằm trong mức
    #   dao động giữa các seed, nên không kết luận được gì từ một lần chạy.
    #
    # Vì vậy ở mục 6.3, lựa chọn "học phần hiệu chỉnh hay dự báo trực tiếp" nằm trong không
    # gian tìm kiếm cùng với mức dropout (kể cả gần 0), để Optuna quyết định theo validation
    # cho từng kiến trúc thay vì áp một lựa chọn cho cả ba. Cuộc tìm kiếm của mỗi kiến trúc
    # bắt đầu bằng hai cấu hình cơ sở (có và không học phần hiệu chỉnh), nên với GRU kết quả
    # của nó không thể kém hơn hai dòng tương ứng của bảng trên.

    # %% [markdown]
    # ### 6.3 Tìm siêu tham số cho từng kiến trúc

    # %%
    dl_results = {}
    for name in DL_MODELS:
        started = time.perf_counter()
        study = tune_network(name, d, train_origins, val_origins, CFG.budget.n_trials_dl, CFG)
        pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
        dl_results[name] = {"config": study.best_trial.user_attrs["config"], "tuning_val_mae": study.best_value, "n_trials": len(study.trials), "n_pruned": pruned}
        chosen = ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in study.best_params.items())
        print(f"{MODEL_LABELS[name]:4s} {len(study.trials)} lần thử ({pruned} bị cắt sớm), MAE validation = {study.best_value:.1f} MW ({time.perf_counter() - started:.0f} giây) | {chosen}")

    # %% [markdown]
    # Ba kiến trúc cho ba kết quả khác nhau:
    #
    # - **GRU** chọn dự báo trực tiếp, mạng hai tầng, dropout gần 0, và đạt 571 MW, thấp hơn
    #   cả hai cấu hình cơ sở (661 và 624 MW).
    # - **MLP** chọn học phần hiệu chỉnh với lớp ẩn rộng nhất (1024 nút) và đạt 630 MW.
    # - **TCN** không tìm được cấu hình nào tốt hơn cấu hình cơ sở của chính nó (828 MW), và
    #   kém hai kiến trúc kia ít nhất khoảng 200 MW. Với bài toán này tích chập nhân quả không
    #   có lợi thế; bài giữ TCN lại như một kết quả âm.
    #
    # Mỗi cuộc tìm kiếm chỉ có 10 lần thử và mỗi lần thử chỉ dùng một seed, nên đây là cấu
    # hình "đủ tốt tìm được trong ngân sách", không phải cấu hình tối ưu.

    # %% [markdown]
    # ### 6.4 Huấn luyện nhiều seed
    #
    # Kết quả của mạng nơ-ron phụ thuộc vào khởi tạo ngẫu nhiên, nên mỗi cấu hình được huấn
    # luyện với nhiều seed. Báo cáo cả trung bình ± độ lệch chuẩn của từng lần chạy, và kết
    # quả khi lấy trung bình dự báo của các seed.

    # %%
    scale = load_json("03_baseline_params")["mase_scale"]
    curves = {}
    for name in DL_MODELS:
        tc = TrainConfig(**dl_results[name]["config"])
        seed_predictions, seed_runs = [], {}
        for seed in CFG.budget.dl_seeds:
            model, history = train_network(tc, d, train_origins, val_origins, seed=seed, cfg=CFG)
            prediction = predict_network(model, d, val_origins, CFG)
            seed_predictions.append(prediction)
            save_predictions(network_frame(f"{name}_s{seed}", prediction, d, val_origins, data), "val", CFG, subdir="seeds")
            save_network(model, tc, f"{name}_s{seed}")
            seed_runs[str(seed)] = {"best_epoch": history["best_epoch"], "lr": history["lr"][: history["best_epoch"]], "val_mae": history["best_val_mae"], "curve": history["val_mae"]}
            curves.setdefault(name, history["val_mae"])
        save_predictions(network_frame(name, np.mean(seed_predictions, axis=0), d, val_origins, data), "val")
        seed_maes = [run["val_mae"] for run in seed_runs.values()]
        dl_results[name].update(seeds=seed_runs, val_mae_mean=float(np.mean(seed_maes)), val_mae_std=float(np.std(seed_maes)))
    save_json(dl_results, "06_dl_training")

    # %%
    seed_table = pd.DataFrame(
        {
            "MAE từng seed: trung bình": {n: dl_results[n]["val_mae_mean"] for n in DL_MODELS},
            "MAE từng seed: độ lệch chuẩn": {n: dl_results[n]["val_mae_std"] for n in DL_MODELS},
            "MAE khi trung bình các seed": {n: score(load_predictions("val", CFG, [n]))["MAE"] for n in DL_MODELS},
            "epoch tốt nhất (từng seed)": {n: ", ".join(str(r["best_epoch"]) for r in dl_results[n]["seeds"].values()) for n in DL_MODELS},
        }
    )
    show_table(seed_table.rename(index=MODEL_LABELS), f"Validation (2018), {len(CFG.budget.dl_seeds)} seed", digits=1)
    save_table(seed_table, "06_dl_seeds")

    fig, ax = plt.subplots(figsize=(FIG_W, 2.8))
    for name, color in zip(DL_MODELS, (BLUE, ORANGE, AQUA)):
        ax.plot(range(1, len(curves[name]) + 1), curves[name], color=color, label=MODEL_LABELS[name])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MAE validation (MW)")
    ax.set_title(f"Đường cong học trên validation (seed {CFG.budget.dl_seeds[0]})")
    ax.legend()
    save_fig(fig, "06_learning_curves")

    # %% [markdown]
    # Với MLP và TCN, trung bình dự báo của ba seed tốt hơn mọi lần huấn luyện riêng lẻ (619
    # so với 630-657 MW; 795 so với 820-828 MW): các lần huấn luyện sai theo những hướng khác
    # nhau nên bù trừ cho nhau.
    #
    # GRU là ngoại lệ cần nói rõ. Hai seed đạt 571 và 572 MW, với epoch tốt nhất là 46 và 48,
    # sát trần 50 epoch. Seed còn lại dừng ở epoch 12 với 693 MW. Tức là với mạng này, quy
    # tắc dừng sớm (6 epoch liền không cải thiện) có lúc dừng quá sớm khi đường cong
    # validation còn nhấp nhô, và 50 epoch có thể chưa đủ để hội tụ hết. Trung bình ba seed
    # (582 MW) vì thế kém hơn hai lần chạy tốt. Quy trình huấn luyện được giữ nguyên để mọi
    # mạng dùng chung một ngân sách; đây là một hạn chế của bài, và nó ảnh hưởng tới phép so
    # sánh với fine-tuning ở bước 7.
    #
    # Từ đây "GRU", "MLP", "TCN" chỉ dự báo trung bình của các seed, còn cột "MAE từng seed"
    # cho biết một lần huấn luyện đơn lẻ đạt mức nào.

    # %% [markdown]
    # ### 6.5 So với Classic ML trên validation

    # %%
    val_scores = score_table(load_predictions("val", CFG, ["naive_24h", "naive_168h", "holt_winters", "tso", "ridge", "rf", "xgb", "lgbm", *DL_MODELS]), scale)
    show_table(val_scores.rename(index=MODEL_LABELS), "Validation (2018): mọi mô hình")
    save_table(val_scores, "06_all_val")
