"""Chạy pipeline dự báo phụ tải: toàn bộ 9 bước hoặc một phần.

Ví dụ::

    python main.py                    # chạy cả 9 bước, chế độ full
    python main.py --mode fast        # chạy thử nhanh để kiểm tra pipeline
    python main.py --step ml          # chỉ chạy bước ml
    python main.py --from dl          # chạy từ bước dl đến hết

Mỗi bước là một file trong ``src/`` và chạy trong một tiến trình riêng, đọc kết quả
của bước trước từ ổ đĩa. Vì vậy có thể chạy lại một bước mà không cần chạy lại từ đầu.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

STEPS = ["data", "eda", "baselines", "features", "ml", "dl", "transfer", "explain", "evaluate"]
ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline dự báo phụ tải điện Pháp theo giờ cho ngày kế tiếp.")
    parser.add_argument("--step", choices=STEPS, help="chỉ chạy một bước")
    parser.add_argument("--from", dest="start", choices=STEPS, help="chạy từ bước này đến hết")
    parser.add_argument("--mode", choices=["full", "fast"], default="full", help="full: tái lập kết quả; fast: chạy thử nhanh")
    args = parser.parse_args()

    if args.step:
        steps = [args.step]
    else:
        steps = STEPS[STEPS.index(args.start) :] if args.start else STEPS

    env = dict(os.environ, STLF_MODE=args.mode, PYTHONIOENCODING="utf-8")
    total = time.perf_counter()
    for number, step in enumerate(steps, 1):
        print(f"\n{'=' * 78}\n[{number}/{len(steps)}] Bước {STEPS.index(step) + 1}: src/{step}.py (chế độ {args.mode})\n{'=' * 78}", flush=True)
        started = time.perf_counter()
        subprocess.run([sys.executable, "-u", "-W", "ignore", "-m", f"src.{step}"], cwd=ROOT, env=env, check=True)
        print(f"--> xong bước {step} sau {time.perf_counter() - started:.0f} giây", flush=True)
    print(f"\nHoàn tất {len(steps)} bước sau {(time.perf_counter() - total) / 60:.1f} phút.")


if __name__ == "__main__":
    main()
