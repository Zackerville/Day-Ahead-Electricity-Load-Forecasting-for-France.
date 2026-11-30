"""Chỉ số sai số, kiểm định Diebold-Mariano và khoảng tin cậy bootstrap.

Quy ước chung: giờ đích có ``is_imputed = True`` (phụ tải không phải số đo gốc)
không được tính vào bất kỳ chỉ số nào.
"""

import numpy as np
import pandas as pd
from scipy import stats

# %% Chỉ số sai số


def mae(y_true, y_pred) -> float:
    """Sai số tuyệt đối trung bình (MW)."""
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true, y_pred) -> float:
    """Căn của sai số bình phương trung bình (MW); phạt nặng các sai số lớn."""
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mape(y_true, y_pred) -> float:
    """Sai số phần trăm tuyệt đối trung bình (%). Dùng được vì phụ tải luôn lớn hơn 0 rất xa."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(100 * np.mean(np.abs(y_true - y_pred) / y_true))


def naive_scale(load: pd.Series, period: int = 24) -> float:
    """Thang đo của MASE: MAE của dự báo naive theo mùa (cùng giờ ``period`` giờ trước) trên tập train."""
    return float((load - load.shift(period)).abs().mean())


def score(frame: pd.DataFrame, scale: float | None = None) -> dict:
    """Các chỉ số của một bảng dự báo, bỏ qua giờ đích không phải số đo gốc.

    ``MASE = MAE / scale``: nhỏ hơn 1 nghĩa là tốt hơn dự báo naive trên tập train.
    """
    valid = frame[~frame["is_imputed"] & frame["y_pred"].notna()]
    result = {
        "MAE": mae(valid["y_true"], valid["y_pred"]),
        "RMSE": rmse(valid["y_true"], valid["y_pred"]),
        "MAPE": mape(valid["y_true"], valid["y_pred"]),
    }
    if scale is not None:
        result["MASE"] = result["MAE"] / scale
    result["n_hours"] = len(valid)
    return result


def score_table(frames: pd.DataFrame, scale: float | None = None) -> pd.DataFrame:
    """Bảng chỉ số của nhiều mô hình (mỗi mô hình một dòng), xếp theo MAE tăng dần."""
    rows = {model: score(group, scale) for model, group in frames.groupby("model")}
    return pd.DataFrame(rows).T.sort_values("MAE")


# %% Sai số theo ngày, kiểm định Diebold-Mariano, bootstrap


def daily_errors(frame: pd.DataFrame) -> pd.DataFrame:
    """Gom sai số theo từng ngày dự báo: tổng sai số tuyệt đối, số giờ hợp lệ và MAE của ngày."""
    valid = frame[~frame["is_imputed"] & frame["y_pred"].notna()]
    abs_error = (valid["y_true"] - valid["y_pred"]).abs()
    daily = abs_error.groupby(valid["origin"]).agg(abs_sum="sum", n="size")
    daily["mae"] = daily["abs_sum"] / daily["n"]
    return daily


def dm_test(loss_a, loss_b, lags: int = 7) -> tuple[float, float]:
    """Kiểm định Diebold-Mariano: hai mô hình có sai số trung bình khác nhau thật không?

    ``loss_a``, ``loss_b`` là chuỗi sai số theo NGÀY của hai mô hình (các giờ trong một
    ngày tương quan mạnh với nhau nên không coi 24 giờ là 24 quan sát độc lập).
    Giả thuyết không: hai mô hình có sai số kỳ vọng bằng nhau.

    Thống kê: ``DM = mean(d) / sqrt(var_dài_hạn(d) / n)`` với ``d = loss_a - loss_b``,
    so với phân phối Student ``n-1`` bậc tự do. Chênh lệch sai số của những ngày gần
    nhau còn tương quan với nhau (một đợt rét làm mô hình sai nhiều ngày liền), nên
    phương sai dài hạn được ước lượng kiểu Newey-West: cộng thêm tự hiệp phương sai đến
    ``lags`` ngày với trọng số giảm dần (Bartlett). Mặc định 7 ngày để phủ chu kỳ tuần.
    Với ``lags = 0`` kiểm định trở thành kiểm định t ghép cặp thông thường.

    Trả về ``(thống kê, p-value hai phía)``. Thống kê âm nghĩa là mô hình A sai ít hơn.
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    n = len(d)
    centered = d - d.mean()
    variance = np.mean(centered**2)
    for lag in range(1, lags + 1):
        variance += 2 * (1 - lag / (lags + 1)) * np.mean(centered[lag:] * centered[:-lag]) * (n - lag) / n
    variance *= n / (n - 1)  # hiệu chỉnh mẫu nhỏ: ước lượng không chệch của phương sai
    if variance <= 0:
        return 0.0, 1.0
    statistic = d.mean() / np.sqrt(variance / n)
    p_value = 2 * stats.t.sf(abs(statistic), df=n - 1)
    return float(statistic), float(p_value)


def dm_matrix(frames: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Ma trận p-value Diebold-Mariano giữa từng cặp mô hình (dùng MAE theo ngày)."""
    daily = pd.DataFrame({m: daily_errors(frames[frames["model"] == m])["mae"] for m in models}).dropna()
    table = pd.DataFrame(np.nan, index=models, columns=models)
    for a in models:
        for b in models:
            if a != b:
                table.loc[a, b] = dm_test(daily[a], daily[b])[1]
    return table


def circular_block_index(n: int, n_boot: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Chỉ số của ``n_boot`` mẫu bootstrap, mỗi mẫu gồm ``n`` ngày ghép từ các khối ``block`` ngày liền nhau.

    Khối được lấy "vòng tròn": khối bắt đầu ở cuối chuỗi thì nối tiếp về đầu chuỗi. Nếu
    không làm vậy, những ngày ở hai đầu chuỗi nằm trong ít khối hơn nên ít được chọn hơn,
    mà tuần cuối năm lại là nơi sai số lớn nhất.
    """
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    return ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(n_boot, -1)[:, :n]


def bootstrap_mae_ci(frame: pd.DataFrame, n_boot: int = 2000, block: int = 7, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Khoảng tin cậy ``1 - alpha`` của MAE bằng bootstrap theo khối.

    Đơn vị lấy mẫu là NGÀY, lấy theo khối ``block`` ngày liền nhau để giữ lại tương
    quan giữa các ngày gần nhau (sai số hôm nay và hôm qua thường cùng chiều).
    """
    daily = daily_errors(frame)
    abs_sum, counts = daily["abs_sum"].to_numpy(), daily["n"].to_numpy()
    index = circular_block_index(len(daily), n_boot, block, np.random.default_rng(seed))
    samples = abs_sum[index].sum(axis=1) / counts[index].sum(axis=1)
    low, high = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)
