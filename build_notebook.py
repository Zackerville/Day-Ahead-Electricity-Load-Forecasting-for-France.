"""Ghép mã nguồn trong ``src/`` thành MỘT notebook tự chứa, rồi (tùy chọn) chạy nó từ đầu đến cuối.

Notebook sinh ra không import gì từ ``src/``: mọi hàm, lớp được chép nguyên văn vào các
ô lệnh. Nhờ vậy bản chia file và bản notebook luôn là cùng một mã nguồn; muốn đổi nội
dung notebook thì sửa file trong ``src/`` rồi chạy lại script này.

Cách dùng::

    python build_notebook.py                 # ghép lại; giữ kết quả đã chạy nếu không ô lệnh nào đổi
    python build_notebook.py --execute       # ghép rồi chạy toàn bộ, lưu kèm kết quả
    python build_notebook.py --execute --mode fast

Quy ước trong các file ``src/*.py``:

- ``# %% [markdown]`` mở một ô văn bản (các dòng chú thích theo sau là nội dung);
- ``# %%`` mở một ô lệnh; ``# %% Tiêu đề`` mở một ô lệnh có dòng tiêu đề phía trên;
- phần nằm trong ``if __name__ == "__main__":`` là phần chạy của bước đó.
"""

import argparse
import ast
import os
import re
import sys
import textwrap
import time
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "notebooks" / "stlf_france.ipynb"

TOOLS = [("config", "0.1 Cấu hình"), ("plots", "0.2 Biểu đồ, bảng và lưu kết quả"), ("metrics", "0.3 Chỉ số và kiểm định thống kê"), ("backtest", "0.4 Khung đánh giá")]
STEPS = [
    ("data", "1. Dữ liệu và tiền xử lý"),
    ("eda", "2. Khám phá dữ liệu"),
    ("baselines", "3. Mô hình mốc"),
    ("features", "4. Feature engineering"),
    ("ml", "5. Classic ML và tinh chỉnh siêu tham số"),
    ("dl", "6. Deep Learning"),
    ("transfer", "7. Học chuyển giao và fine-tuning"),
    ("explain", "8. Giải thích mô hình"),
    ("evaluate", "9. Đánh giá trên tập test"),
]

INTRO = """\
# Dự báo phụ tải điện quốc gia Pháp theo giờ cho ngày kế tiếp

**Bài toán.** Mỗi ngày lúc 23:00 UTC (0 giờ ở Pháp vào mùa đông), dự báo 24 giá trị phụ tải
điện theo giờ của ngày kế tiếp. Đơn vị vận hành lưới dùng dự báo này để lên kế hoạch huy
động nhà máy, nên sai số quy được ra chi phí.

**Dữ liệu.** Open Power System Data, 2015-2019: phụ tải theo giờ (nguồn ENTSO-E), nhiệt độ
và bức xạ mặt trời tổng hợp theo quốc gia. Train 2015-2017, validation 2018, test 2019.
Phần 7 dùng thêm số liệu của 8 nước châu Âu khác trong cùng bộ dữ liệu để huấn luyện trước.

**Notebook này** chứa toàn bộ pipeline trong một file và chạy được từ ô đầu đến ô cuối:

| Phần | Nội dung |
|---|---|
| 0 | Thiết lập: thư viện, cấu hình, công cụ dùng chung |
| 1 | Tải dữ liệu, kiểm tra chất lượng, làm sạch |
| 2 | Khám phá dữ liệu |
| 3 | Mô hình mốc: naive, Holt-Winters, dự báo của đơn vị vận hành |
| 4 | Feature engineering và kiểm tra rò rỉ dữ liệu |
| 5 | Classic ML: Ridge, Random Forest, XGBoost, LightGBM; tinh chỉnh bằng Optuna |
| 6 | Deep Learning: MLP, GRU, TCN và các kỹ thuật huấn luyện |
| 7 | Học chuyển giao: huấn luyện trước trên 8 nước khác, fine-tuning cho Pháp |
| 8 | Giải thích mô hình: SHAP, permutation importance, Integrated Gradients |
| 9 | Huấn luyện lần cuối và đánh giá trên tập test |

**Hai nguyên tắc xuyên suốt.** (1) Không dùng thông tin tương lai: mọi đặc trưng chỉ lấy
phụ tải đến giờ cuối cùng trước gốc dự báo, và có phép thử tự động kiểm tra điều này.
(2) Tập test 2019 chỉ được dùng ở phần 9, sau khi mọi lựa chọn đã chốt bằng 2015-2018.

**Thời gian chạy.** Chế độ `full` tái lập toàn bộ kết quả và mất khoảng một tiếng rưỡi đến hai tiếng trên GPU; đặt
`MODE = "fast"` ở phần 0.1 để chạy thử trong vài phút (kết quả của chế độ này không dùng để
báo cáo). Lần đầu notebook tự tải khoảng 364 MB dữ liệu.
"""

SETUP = '''\
# Cài các thư viện còn thiếu (chỉ cài khi chưa có), rồi tắt các cảnh báo không liên quan.
import importlib.util
import subprocess
import sys
import warnings

REQUIRED = {
    "numpy": "numpy", "pandas": "pandas", "scipy": "scipy", "sklearn": "scikit-learn",
    "statsmodels": "statsmodels", "matplotlib": "matplotlib", "lightgbm": "lightgbm",
    "xgboost": "xgboost", "optuna": "optuna", "shap": "shap", "holidays": "holidays", "torch": "torch",
}
missing = [package for module, package in REQUIRED.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
warnings.filterwarnings("ignore")
print("Python", sys.version.split()[0], "| thư viện cài thêm:", missing or "không")
'''


def to_markdown(text: str) -> str:
    """Đổi docstring kiểu reStructuredText sang Markdown: ``mã`` thành `mã`, khối ``::`` thành khối mã."""
    text = textwrap.dedent(text).strip()
    lines, output, in_block = text.split("\n"), [], False
    for line in lines:
        if in_block:
            if line.strip() == "" or line.startswith("    "):
                output.append(line[4:] if line.startswith("    ") else line)
                continue
            while output and output[-1] == "":  # dòng trống cuối khối mã
                output.pop()
            output += ["```", ""]
            in_block = False
        if line.rstrip().endswith("::"):
            output += [line.rstrip()[:-2].rstrip() + ":" if line.strip() != "::" else "", "", "```"]
            in_block = True
            continue
        output.append(line)
    if in_block:
        while output and output[-1] == "":
            output.pop()
        output.append("```")
    return re.sub(r"``([^`]+)``", r"`\1`", "\n".join(output))


def strip_src_imports(code: str) -> str:
    """Bỏ các lệnh ``from src... import ...``: trong notebook mọi thứ đã được định nghĩa ở ô phía trên."""
    lines = code.split("\n")
    remove = set()
    for node in ast.parse(code).body:
        is_src = (isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "src") or (
            isinstance(node, ast.Import) and any(alias.name.split(".")[0] == "src" for alias in node.names)
        )
        if is_src:
            remove.update(range(node.lineno - 1, node.end_lineno))
    return "\n".join(line for number, line in enumerate(lines) if number not in remove)


def split_cells(source: str) -> list[tuple[str, str]]:
    """Tách mã nguồn thành các ô theo dấu ``# %%``; trả về danh sách ``(loại, nội dung)``."""
    cells, kind, title, buffer = [], "code", "", []

    def flush() -> None:
        body = "\n".join(buffer).strip("\n")
        if kind == "markdown":
            text = "\n".join(re.sub(r"^# ?", "", line) for line in body.split("\n")).strip()
            if text:
                cells.append(("markdown", text))
        else:
            code = strip_src_imports(body).strip("\n") if body.strip() else ""
            code = re.sub(r"\n{4,}", "\n\n\n", code)
            if title:
                cells.append(("markdown", f"**{title}**"))
            if code.strip():
                cells.append(("code", code))

    for line in source.split("\n"):
        marker = re.match(r"^# %%\s*(.*)$", line)
        if marker:
            flush()
            label = marker.group(1).strip()
            kind = "markdown" if label == "[markdown]" else "code"
            title = "" if kind == "markdown" else label
            buffer = []
        else:
            buffer.append(line)
    flush()
    return cells


def module_cells(name: str) -> tuple[str, list[tuple[str, str]], list[tuple[str, str]]]:
    """Đọc một file trong ``src/``; trả về ``(docstring, các ô định nghĩa, các ô của phần chạy)``."""
    source = (ROOT / "src" / f"{name}.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    docstring = ast.get_docstring(tree) or ""
    lines = source.split("\n")
    first = tree.body[0]
    start = first.end_lineno if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) else 0
    main = next((n for n in tree.body if isinstance(n, ast.If) and "__name__" in ast.unparse(n.test)), None)
    end = main.lineno - 1 if main else len(lines)
    definitions = split_cells("\n".join(lines[start:end]))
    run = split_cells(textwrap.dedent("\n".join(lines[main.lineno :]))) if main else []
    return docstring, definitions, run


def build() -> nbformat.NotebookNode:
    cells = [new_markdown_cell(INTRO), new_markdown_cell("## 0. Thiết lập và công cụ dùng chung"), new_code_cell(SETUP)]

    def add(pairs: list[tuple[str, str]]) -> None:
        cells.extend(new_markdown_cell(text) if kind == "markdown" else new_code_cell(text) for kind, text in pairs)

    for name, title in TOOLS:
        docstring, definitions, _ = module_cells(name)
        cells.append(new_markdown_cell(f"### {title}\n\n{to_markdown(docstring)}"))
        add(definitions)
    for name, title in STEPS:
        docstring, definitions, run = module_cells(name)
        # Dòng đầu của docstring có dạng "Bước N - Tên: mô tả"; tiêu đề đã nêu tên nên chỉ giữ phần mô tả.
        first_line, _, rest = docstring.partition("\n")
        described = re.match(r"^Bước \d+ - [^:]*:\s*(.+)$", first_line)
        lead = described.group(1)[0].upper() + described.group(1)[1:] if described else ""
        docstring = f"{lead}\n{rest}" if lead else rest
        cells.append(new_markdown_cell(f"## {title}\n\n{to_markdown(docstring)}"))
        cells.append(new_markdown_cell("#### Các hàm của bước này"))
        add(definitions)
        add(run)
    notebook = new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    notebook.metadata["language_info"] = {"name": "python"}
    return notebook


def execute(notebook: nbformat.NotebookNode, mode: str, root: Path | None = None) -> float:
    """Chạy notebook từ ô đầu đến ô cuối bằng chính trình thông dịch Python đang chạy script này.

    ``root``: thư mục để notebook đọc dữ liệu và ghi kết quả (mặc định là thư mục dự án).
    Đặt sang một thư mục khác để chạy thử mà không ghi đè kết quả hiện có.
    """
    from ipykernel.kernelspec import install
    from nbclient import NotebookClient

    install(prefix=sys.prefix, kernel_name="stlf", display_name="Python (stlf)")  # kernel trỏ đúng môi trường hiện tại
    os.environ["STLF_MODE"] = mode
    if root is not None:
        os.environ["STLF_ROOT"] = str(root)
    else:
        os.environ.pop("STLF_ROOT", None)
    started = time.perf_counter()
    client = NotebookClient(notebook, timeout=None, kernel_name="stlf", resources={"metadata": {"path": str(OUTPUT.parent)}})
    client.execute()
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return time.perf_counter() - started


def keep_outputs_if_unchanged(notebook: nbformat.NotebookNode, previous: Path) -> str:
    """Giữ lại kết quả đã chạy của notebook cũ nếu mọi ô lệnh vẫn giống hệt; trả về một dòng mô tả việc đã làm.

    Sửa lời dẫn (ô văn bản) không làm kết quả sai, nên không cần chạy lại cả giờ đồng hồ.
    Chỉ cần MỘT ô lệnh khác đi là kết quả cũ không còn đáng tin: khi đó notebook được ghi
    ra không kèm kết quả và phải chạy lại bằng ``--execute``.
    """
    if not previous.exists():
        return "chưa có notebook cũ"
    old_code = [cell for cell in nbformat.read(previous, as_version=4).cells if cell.cell_type == "code"]
    new_code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    if not any(cell.get("outputs") for cell in old_code):
        return "notebook cũ chưa có kết quả"
    if [cell.source for cell in old_code] != [cell.source for cell in new_code]:
        return "MÃ ĐÃ ĐỔI so với notebook đã chạy: kết quả cũ bị bỏ, cần chạy lại bằng --execute"
    for new, old in zip(new_code, old_code):
        new.outputs, new.execution_count = old.outputs, old.execution_count
    return "mã không đổi: giữ nguyên kết quả đã chạy, chỉ cập nhật lời dẫn"


def main() -> None:
    parser = argparse.ArgumentParser(description="Ghép src/ thành một notebook tự chứa.")
    parser.add_argument("--execute", action="store_true", help="chạy notebook sau khi ghép và lưu kèm kết quả")
    parser.add_argument("--mode", choices=["full", "fast"], default="full")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--root", type=Path, default=None, help="thư mục dữ liệu và kết quả khi chạy thử (mặc định: thư mục dự án)")
    args = parser.parse_args()

    notebook = build()
    n_code = sum(cell.cell_type == "code" for cell in notebook.cells)
    print(f"Đã ghép {len(notebook.cells)} ô ({n_code} ô lệnh) từ {len(TOOLS) + len(STEPS)} file trong src/")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.execute:
        try:
            seconds = execute(notebook, args.mode, args.root)
            print(f"Chạy xong toàn bộ notebook ở chế độ {args.mode} sau {seconds / 60:.1f} phút")
        finally:
            nbformat.write(notebook, args.output)  # lưu cả khi lỗi, để xem được ô nào hỏng
    else:
        print(f"Kết quả đã chạy: {keep_outputs_if_unchanged(notebook, args.output)}")
        nbformat.write(notebook, args.output)
    print(f"Đã lưu {args.output}")


if __name__ == "__main__":
    main()
