"""Bước 1 - Dữ liệu: tải về, kiểm tra chất lượng và làm sạch.

Nguồn: Open Power System Data (OPSD), hai gói ``time_series`` (phụ tải theo giờ,
lấy từ ENTSO-E Transparency) và ``weather_data`` (thời tiết theo giờ tổng hợp theo
quốc gia). Bước này cho ra một bảng theo giờ liên tục, không còn giá trị thiếu,
lưu ở ``data/processed/``. File gốc trong ``data/raw/`` chỉ được đọc, không bị sửa.
"""

import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CFG, Config
from src.plots import save_table, show_table

# %% Tải dữ liệu gốc

OPSD_FILES = {
    "time_series": {
        "url": "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv",
        "name": "time_series_60min_singleindex.csv",
        "size": 130_339_665,
    },
    "weather": {
        "url": "https://data.open-power-system-data.org/weather_data/2020-09-16/weather_data.csv",
        "name": "weather_data.csv",
        "size": 233_540_027,
    },
}


def download_file(url: str, dest: Path, expected_size: int | None = None, retries: int = 3) -> Path:
    """Tải một file về ``dest``; bỏ qua nếu file đã có và đúng kích thước.

    Ghi vào file tạm ``.part`` rồi mới đổi tên, để một lần tải dở không bị nhầm là file hoàn chỉnh.
    """
    dest = Path(dest)
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "python-data-downloader"})
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as out:
                total = int(response.headers.get("Content-Length") or 0)
                done, next_report = 0, 0.25
                while block := response.read(1 << 20):
                    out.write(block)
                    done += len(block)
                    if total and done / total >= next_report:
                        print(f"  {dest.name}: {done / 1e6:.0f}/{total / 1e6:.0f} MB")
                        next_report += 0.25
            break
        except OSError as error:
            if attempt == retries:
                raise
            print(f"  Lỗi mạng ({error}); thử lại lần {attempt + 1}/{retries} ...")
            time.sleep(5 * attempt)
    if expected_size is not None and part.stat().st_size != expected_size:
        size = part.stat().st_size
        part.unlink()
        raise OSError(f"{dest.name}: tải được {size} byte, cần {expected_size} byte")
    part.replace(dest)
    return dest


def download_raw(cfg: Config = CFG) -> None:
    """Tải hai file OPSD (khoảng 364 MB) về ``data/raw/`` nếu chưa có."""
    for item in OPSD_FILES.values():
        path = cfg.raw_dir / item["name"]
        if not (path.exists() and path.stat().st_size == item["size"]):
            print(f"Đang tải {item['name']} ({item['size'] / 1e6:.0f} MB) ...")
        download_file(item["url"], path, item["size"])


# %% Đọc dữ liệu gốc


RAW_COLUMNS = {
    "time_series": {"load_actual_entsoe_transparency": "load", "load_forecast_entsoe_transparency": "tso_forecast"},
    "weather": {"temperature": "temp", "radiation_direct_horizontal": "rad_direct", "radiation_diffuse_horizontal": "rad_diffuse"},
}


def load_raw_countries(countries: list[str], cfg: Config = CFG) -> dict[str, pd.DataFrame]:
    """Đọc các cột của nhiều quốc gia từ hai file gốc; trả về một bảng theo giờ cho mỗi nước.

    Chỉ đọc các cột cần dùng (``usecols``) vì file gốc có tới 300 cột, và mỗi file chỉ
    đọc một lần cho mọi nước. Mỗi bảng có chỉ số thời gian UTC đủ mọi giờ trong phạm vi
    nghiên cứu; giờ nào nguồn không có số liệu thì để NaN để bước kiểm tra chất lượng
    nhìn thấy.

    Cột: ``load`` (phụ tải thực đo, MW), ``tso_forecast`` (dự báo ngày-tới của đơn
    vị vận hành lưới, MW), ``temp`` (nhiệt độ, °C), ``rad_direct`` và
    ``rad_diffuse`` (bức xạ trực tiếp và khuếch tán trên mặt ngang, W/m²).
    """
    hours = pd.date_range(cfg.data_start, cfg.data_end, freq="h", inclusive="left", name="time")
    tables = {country: [] for country in countries}
    for key, names in RAW_COLUMNS.items():
        path = cfg.raw_dir / OPSD_FILES[key]["name"]
        available = set(pd.read_csv(path, nrows=0).columns)
        wanted = [f"{country}_{suffix}" for country in countries for suffix in names if f"{country}_{suffix}" in available]
        raw = pd.read_csv(path, usecols=["utc_timestamp", *wanted], parse_dates=["utc_timestamp"]).set_index("utc_timestamp")
        for country in countries:
            part = pd.DataFrame({short: raw.get(f"{country}_{suffix}") for suffix, short in names.items()}, index=raw.index)
            tables[country].append(part.astype(float).reindex(hours))
    return {country: pd.concat(parts, axis=1) for country, parts in tables.items()}


def load_raw(cfg: Config = CFG) -> pd.DataFrame:
    """Đọc dữ liệu gốc của quốc gia đang nghiên cứu (``cfg.country``)."""
    return load_raw_countries([cfg.country], cfg)[cfg.country]


# %% Kiểm tra chất lượng


def find_gaps(series: pd.Series) -> pd.DataFrame:
    """Liệt kê các đoạn thiếu liên tiếp: giờ bắt đầu, giờ kết thúc, số giờ."""
    missing = series.isna().to_numpy()
    rows = []
    start = None
    for i, is_missing in enumerate(missing):
        if is_missing and start is None:
            start = i
        if start is not None and (not is_missing or i == len(missing) - 1):
            end = i if is_missing else i - 1
            rows.append({"start": series.index[start], "end": series.index[end], "n_hours": end - start + 1})
            start = None
    return pd.DataFrame(rows, columns=["start", "end", "n_hours"])


def audit_quality(table: pd.DataFrame) -> pd.DataFrame:
    """Bảng kiểm tra chất lượng từng cột: thiếu bao nhiêu, đoạn thiếu dài nhất, khoảng giá trị."""
    rows = {}
    for name in table.columns:
        series = table[name].astype(float)
        gaps = find_gaps(series)
        rows[name] = {
            "n_hours": len(series),
            "n_missing": int(series.isna().sum()),
            "pct_missing": 100 * series.isna().mean(),
            "n_gaps": len(gaps),
            "longest_gap_h": int(gaps["n_hours"].max()) if len(gaps) else 0,
            "min": series.min(),
            "mean": series.mean(),
            "max": series.max(),
        }
    return pd.DataFrame(rows).T


def flag_repeats(load: pd.Series) -> pd.Series:
    """Gắn cờ "giá trị kẹt": giờ có phụ tải bằng ĐÚNG giá trị của giờ liền trước.

    Phụ tải quốc gia ghi theo MW nguyên và thường đổi hàng trăm đến hàng nghìn MW mỗi
    giờ, nên hai giờ liên tiếp trùng khít nhau gần như không xảy ra tự nhiên. Khi nó
    xuất hiện, nhất là giữa lúc phụ tải đang tăng hoặc giảm mạnh, đó là dấu hiệu nguồn
    dữ liệu đã chép giá trị giờ trước vào một giờ bị mất số đo.
    """
    return (load.diff() == 0).fillna(False)


def flag_interpolated(load: pd.Series) -> pd.Series:
    """Gắn cờ giá trị do NGUỒN dữ liệu nội suy: số không nguyên trong một chuỗi ghi theo MW nguyên.

    Phụ tải của Pháp trên ENTSO-E là số nguyên. Một vài giờ lại mang giá trị lẻ như
    48878,6667 hay 56530,5, và nằm đúng trên đoạn thẳng nối hai giờ kề hai bên: nguồn
    đã nội suy tuyến tính qua những chỗ mất số đo (phần lớn rơi vào đêm đổi giờ mùa
    hè). Đó không phải số đo, và phép nội suy còn dùng cả giá trị SAU chỗ trống, nên
    các giờ này được xử lý như giờ thiếu.

    Quy tắc chỉ áp dụng khi chuỗi gần như toàn số nguyên (trên 99%); với nước ghi phụ
    tải bằng số thực thì không suy ra được gì từ phần lẻ.
    """
    known = load.dropna()
    if len(known) == 0 or (known % 1 == 0).mean() < 0.99:
        return pd.Series(False, index=load.index)
    return (load.notna() & (load % 1 != 0)).rename(None)


def expected_chance_repeats(load: pd.Series, window: float = 50.0) -> float:
    """Ước lượng số lần trùng khít xảy ra do ngẫu nhiên, để so với số lần quan sát được.

    Đếm số giờ có mức thay đổi rất nhỏ nhưng khác 0 (trong khoảng ±``window`` MW) rồi
    chia cho số giá trị nguyên khác 0 trong khoảng đó; kết quả là số giờ kỳ vọng rơi
    đúng vào mức thay đổi bằng 0.
    """
    change = load.diff()
    near_zero = ((change.abs() <= window) & (change != 0)).sum()
    return float(near_zero / (2 * window))


# %% Làm sạch


def impute_causal(load: pd.Series, period: int = 24) -> pd.Series:
    """Điền giá trị thiếu CHỈ bằng thông tin quá khứ (quy tắc nhân quả).

    Với giờ thiếu ``t`` thuộc một đoạn thiếu bắt đầu ngay sau giờ ``s`` (giờ cuối
    cùng còn số đo)::

        y[t] = y[t - 24h] + (y[s] - y[s - 24h])

    tức lấy giá trị cùng giờ hôm trước, cộng với mức chênh "hôm nay so với hôm
    qua" quan sát được ngay trước khi mất số liệu. Nội suy tuyến tính chính xác hơn
    một chút nhưng dùng giá trị SAU đoạn thiếu; nếu đoạn thiếu vắt qua gốc dự báo
    thì thông tin tương lai sẽ lọt vào đặc trưng, nên không dùng.

    Giờ thiếu ở ngay đầu chuỗi (chưa có 24 giờ lịch sử) được điền bằng giá trị hợp
    lệ kế tiếp; các giờ này nằm trong giai đoạn khởi động và không dùng để huấn luyện.
    """
    values = load.to_numpy(dtype=float).copy()
    missing = np.isnan(values)
    offset = 0.0
    for i in np.flatnonzero(missing):
        if i == 0 or not missing[i - 1]:  # giờ đầu tiên của một đoạn thiếu
            s = i - 1
            has_reference = s - period >= 0 and not np.isnan(values[s]) and not np.isnan(values[s - period])
            offset = values[s] - values[s - period] if has_reference else 0.0
        if i - period >= 0 and not np.isnan(values[i - period]):
            values[i] = values[i - period] + offset
    return pd.Series(values, index=load.index, name=load.name).bfill()


def clean(raw: pd.DataFrame, cfg: Config = CFG) -> pd.DataFrame:
    """Làm sạch phụ tải: coi giá trị kẹt và giá trị do nguồn nội suy như giá trị thiếu, rồi điền theo quy tắc nhân quả.

    Cột ``is_imputed`` đánh dấu mọi giờ mà pipeline nhận ra phụ tải không phải số đo
    gốc (thiếu, kẹt, hoặc mang dấu vết nội suy). Các giờ này không được dùng làm đích
    khi huấn luyện và không tính vào chỉ số đánh giá.
    """
    suspect = flag_repeats(raw["load"]) | flag_interpolated(raw["load"])
    data = raw.copy()
    data["is_imputed"] = raw["load"].isna() | suspect
    data["load"] = impute_causal(raw["load"].mask(suspect))
    return data[["load", "is_imputed", "tso_forecast", "temp", "rad_direct", "rad_diffuse"]]


def save_processed(data: pd.DataFrame, cfg: Config = CFG) -> None:
    cfg.processed_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(cfg.processed_path, index_label="time")


def load_processed(cfg: Config = CFG) -> pd.DataFrame:
    """Đọc bảng dữ liệu đã làm sạch (kết quả của bước 1)."""
    data = pd.read_csv(cfg.processed_path, parse_dates=["time"], index_col="time")
    data["is_imputed"] = data["is_imputed"].astype(bool)
    return data


if __name__ == "__main__":
    # %% [markdown]
    # ### 1.1 Tải và đọc dữ liệu
    #
    # Hai file gốc nặng khoảng 364 MB nên chỉ tải một lần; lần chạy sau dùng lại file đã có.
    # Phạm vi nghiên cứu là 2015-2019 vì dữ liệu thời tiết của OPSD kết thúc cuối năm 2019,
    # đồng thời tránh được giai đoạn COVID-19 làm thay đổi hành vi tiêu thụ điện.

    # %%
    download_raw(CFG)
    raw = load_raw(CFG)
    print(f"Số giờ: {len(raw)} | từ {raw.index[0]} đến {raw.index[-1]} (UTC)")
    show_table(raw.iloc[2:7], "Năm dòng đầu có số liệu")

    # %% [markdown]
    # ### 1.2 Kiểm tra chất lượng
    #
    # Ba câu hỏi: thiếu bao nhiêu giờ và thiếu thành những đoạn dài bao nhiêu;
    # khoảng giá trị có hợp lý không; có giờ nào mang dấu hiệu lỗi ghi số liệu không.

    # %%
    audit_before = audit_quality(raw)
    show_table(audit_before, "Chất lượng dữ liệu gốc")
    gaps = find_gaps(raw["load"])
    show_table(gaps, "Các đoạn thiếu của phụ tải")

    # %% [markdown]
    # Ngoài giờ thiếu, chuỗi còn có **giá trị kẹt**: giờ có phụ tải trùng khít giờ liền trước.
    # Ô dưới so số lần quan sát được với số lần kỳ vọng nếu chỉ do ngẫu nhiên, và xem một ví dụ.

    # %%
    repeats = flag_repeats(raw["load"])
    print(f"Số giờ trùng khít giờ trước: {int(repeats.sum())}")
    print(f"Số lần kỳ vọng nếu chỉ do ngẫu nhiên: khoảng {expected_chance_repeats(raw['load']):.0f}")
    show_table(repeats.groupby(raw.index.year).sum().rename("số giờ kẹt").to_frame().T, "Theo năm")

    example = pd.Timestamp("2018-06-20 05:00", tz="UTC")
    window = pd.date_range(example - pd.Timedelta(hours=2), periods=5, freq="h")
    show_table(
        pd.DataFrame(
            {
                "phụ tải (MW)": raw.loc[window, "load"],
                "cùng giờ hôm trước (MW)": raw["load"].shift(24)[window],
                "giá trị kẹt": repeats[window],
            }
        ),
        "Ví dụ: sáng 20/06/2018, phụ tải đang tăng thì một giờ bị chép lại",
        digits=0,
    )

    # %% [markdown]
    # Dấu hiệu thứ ba là **giá trị do nguồn nội suy**. Phụ tải của Pháp được ghi theo MW
    # nguyên, nhưng một số giờ mang giá trị lẻ và nằm đúng trên đoạn thẳng nối hai giờ kề hai
    # bên: nguồn dữ liệu đã tự lấp chỗ trống bằng nội suy tuyến tính. Những giờ này không phải
    # số đo, nên cũng được coi như giờ thiếu.

    # %%
    interpolated = flag_interpolated(raw["load"])
    print(f"Số giờ có giá trị lẻ (dấu vết nội suy của nguồn): {int(interpolated.sum())}")
    example = pd.Timestamp("2019-10-26 23:00", tz="UTC")
    window = pd.date_range(example - pd.Timedelta(hours=1), periods=4, freq="h")
    line = np.linspace(raw.loc[window[0], "load"], raw.loc[window[-1], "load"], len(window))
    show_table(
        pd.DataFrame({"phụ tải (MW)": raw.loc[window, "load"], "đoạn thẳng nối hai đầu (MW)": line, "giá trị lẻ": interpolated[window]}),
        "Ví dụ: đêm đổi sang giờ mùa đông 27/10/2019, hai giờ giữa nằm đúng trên đoạn thẳng",
        digits=2,
    )

    # %% [markdown]
    # Chuỗi cũng được rà tìm "gai cô lập" (một giờ lệch hẳn khỏi hai giờ kề). Có vài giờ đáng
    # ngờ, ví dụ 11:00 UTC ngày 19/08/2017 tụt 6,5 GW trong đúng một giờ. Tuy nhiên hình dạng
    # phụ tải trong ngày thay đổi hợp lệ theo giờ mùa hè và giờ mặt trời lặn, nên không có
    # tiêu chí tự động nào tách được lỗi đo khỏi biến động thật. Các giờ đó được giữ nguyên:
    # chỉ sửa dữ liệu khi có tiêu chí khách quan. Cùng lý do, nếu nguồn đã nội suy một giờ nào
    # đó mà kết quả tình cờ là số nguyên thì pipeline không nhận ra được; cờ `is_imputed` vì
    # thế chỉ bao các giờ có dấu hiệu khách quan.

    # %% [markdown]
    # ### 1.3 Làm sạch
    #
    # Giờ thiếu, giờ kẹt và giờ do nguồn nội suy được điền bằng quy tắc nhân quả (chỉ dùng quá
    # khứ) và được đánh dấu ở cột `is_imputed` để loại khỏi việc chấm điểm.

    # %%
    data = clean(raw, CFG)
    audit_after = audit_quality(data.drop(columns="is_imputed"))
    show_table(audit_after[["n_missing", "min", "mean", "max"]], "Sau khi làm sạch")
    by_split = pd.Series(
        {
            "train (2015-2017)": int(data.loc[: CFG.val_start - pd.Timedelta(hours=1), "is_imputed"].sum()),
            "validation (2018)": int(data.loc[CFG.val_start : CFG.test_start - pd.Timedelta(hours=1), "is_imputed"].sum()),
            "test (2019)": int(data.loc[CFG.test_start :, "is_imputed"].sum()),
        },
        name="số giờ được điền",
    )
    show_table(by_split.to_frame())

    # %%
    save_processed(data, CFG)
    save_table(audit_before, "01_data_quality_raw")
    save_table(gaps, "01_load_gaps", index=False)
    print(f"Đã lưu {len(data)} giờ vào {CFG.processed_path.relative_to(CFG.root)}")
