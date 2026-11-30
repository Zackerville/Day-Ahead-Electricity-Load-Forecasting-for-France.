"""Quy ước trình bày biểu đồ và bảng, dùng chung cho mọi bước.

Bảng màu đã được kiểm tra khả năng phân biệt cho người mù màu. Quy tắc dùng:

- một chuỗi dữ liệu thì dùng màu ``BLUE`` và không cần chú giải;
- nhiều chuỗi thì lấy màu theo đúng thứ tự trong ``SERIES`` và luôn có chú giải;
- độ lớn liên tục dùng dải một màu ``CMAP_SEQ``; giá trị có dấu dùng ``CMAP_DIV``
  (xanh - xám trung tính - đỏ);
- không vẽ hai trục tung trên cùng một đồ thị.
"""

import matplotlib


def in_notebook() -> bool:
    """Đang chạy trong Jupyter (True) hay chạy bằng lệnh python thông thường (False)."""
    try:
        from IPython import get_ipython

        shell = get_ipython()
        return shell is not None and shell.__class__.__name__ == "ZMQInteractiveShell"
    except Exception:
        return False


if not in_notebook():
    matplotlib.use("Agg")  # chạy bằng dòng lệnh: chỉ lưu file, không mở cửa sổ

import json

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.config import CFG

# %% Bảng màu và kiểu trình bày

INK = "#191919"  # chữ chính
INK_2 = "#666666"  # chữ phụ: nhãn trục, chú giải
GRID = "#e7e7e7"  # lưới
AXIS = "#c2c2c2"  # trục
MUTED = "#9c9c9c"  # chuỗi làm nền (ví dụ giá trị thực) khi cần nhấn chuỗi khác

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = SERIES

_BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CMAP_SEQ = LinearSegmentedColormap.from_list("stlf_seq", _BLUES)
CMAP_DIV = LinearSegmentedColormap.from_list("stlf_div", [BLUE, "#efefef", RED])

FIG_W = 6.3  # inch, vừa bề ngang phần chữ của trang A4


def apply_style() -> None:
    """Đặt kiểu trình bày chung cho matplotlib."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
            "font.size": 9,
            "text.color": INK,
            "axes.titlesize": 10,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 8,
            "axes.labelsize": 9,
            "axes.labelcolor": INK_2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.prop_cycle": plt.cycler(color=SERIES),
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "lines.linewidth": 1.5,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "legend.frameon": False,
            "legend.fontsize": 8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,  # nhúng font để chữ tiếng Việt hiển thị đúng trong PDF
        }
    )


apply_style()

# %% Lưu hình và hiển thị bảng


def save_fig(fig, name: str, cfg=CFG) -> None:
    """Lưu hình dạng PDF (cho báo cáo) và PNG (xem nhanh) vào thư mục hình.

    Trong notebook hình được hiển thị ngay dưới ô lệnh; khi chạy bằng dòng lệnh thì đóng lại.
    """
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.figures_dir / f"{name}.pdf")
    fig.savefig(cfg.figures_dir / f"{name}.png")
    if in_notebook():
        plt.show()
    else:
        plt.close(fig)


def show_table(table: pd.DataFrame, title: str | None = None, digits: int = 2) -> None:
    """In một bảng: dạng bảng đẹp trong notebook, dạng chữ khi chạy bằng dòng lệnh."""
    if title:
        print(f"\n{title}")
    table = table.copy()
    numeric = table.select_dtypes("number").columns
    table[numeric] = table[numeric].round(digits)
    if in_notebook():
        from IPython.display import display

        display(table)
    else:
        with pd.option_context("display.width", 200, "display.max_columns", 30):
            print(table.to_string())


def save_table(table: pd.DataFrame, name: str, cfg=CFG, index: bool = True) -> None:
    """Lưu bảng kết quả ra CSV trong thư mục kết quả."""
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(cfg.results_dir / f"{name}.csv", index=index, encoding="utf-8")


def save_json(obj, name: str, cfg=CFG) -> None:
    """Lưu một đối tượng (tham số tốt nhất, cấu hình mô hình) ra JSON trong thư mục kết quả."""
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    with open(cfg.results_dir / f"{name}.json", "w", encoding="utf-8") as out:
        json.dump(obj, out, ensure_ascii=False, indent=2)


def load_json(name: str, cfg=CFG):
    with open(cfg.results_dir / f"{name}.json", encoding="utf-8") as source:
        return json.load(source)


def local_naive(times: pd.DatetimeIndex, cfg=CFG) -> pd.DatetimeIndex:
    """Đổi mốc thời gian UTC sang giờ địa phương (bỏ múi giờ) để đặt lên trục hoành."""
    return times.tz_convert(cfg.tz_local).tz_localize(None)


def date_axis(ax, fmt: str = "%d/%m", interval: int = 1) -> None:
    """Định dạng trục hoành theo ngày."""
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=interval))
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))


def legend_below(ax, ncol: int = 3, y: float = -0.16) -> None:
    """Đặt chú giải bên dưới đồ thị để không che dữ liệu."""
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, handlelength=1.6, columnspacing=1.6)
