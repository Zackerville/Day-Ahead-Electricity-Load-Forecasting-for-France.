"""Dự báo phụ tải điện quốc gia Pháp theo giờ cho ngày kế tiếp.

Công cụ dùng chung:

- ``config``    cấu hình: đường dẫn, mốc chia tập, seed, ngân sách tính toán
- ``plots``     quy ước trình bày biểu đồ và bảng
- ``metrics``   chỉ số sai số, kiểm định Diebold-Mariano, khoảng tin cậy bootstrap
- ``backtest``  gốc dự báo, chia tập theo thời gian, cross-validation, bảng dự báo chuẩn

Tám bước của pipeline (mỗi file: hàm ở trên, phần chạy ở dưới):

1. ``data``      tải dữ liệu OPSD, kiểm tra chất lượng, làm sạch
2. ``eda``       khám phá dữ liệu
3. ``baselines`` mô hình mốc: naive theo mùa, Holt-Winters, dự báo của đơn vị vận hành
4. ``features``  feature engineering không rò rỉ dữ liệu
5. ``ml``        Classic ML và tinh chỉnh siêu tham số bằng Optuna
6. ``dl``        Deep Learning bằng PyTorch
7. ``explain``   giải thích mô hình: SHAP, permutation importance, Integrated Gradients
8. ``evaluate``  huấn luyện lần cuối và đánh giá trên tập test

Chạy một bước: ``python -m src.data``. Chạy tất cả: ``python main.py``.
"""
