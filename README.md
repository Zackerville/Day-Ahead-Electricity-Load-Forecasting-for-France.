# Dự báo phụ tải điện quốc gia Pháp theo giờ cho ngày kế tiếp

Bài tập lớn môn **Lập trình cho Khoa học dữ liệu và AI**: một pipeline hoàn chỉnh từ dữ liệu thô đến mô hình đã đánh giá, làm bằng cả Classic Machine Learning và Deep Learning, có fine-tuning và giải thích mô hình.

## Bài toán

Mỗi ngày lúc 23:00 UTC (0 giờ ở Pháp vào mùa đông), dự báo 24 giá trị phụ tải điện theo giờ của ngày kế tiếp. Mô hình chỉ được dùng phụ tải thực đo đến hết giờ liền trước thời điểm ra dự báo, cùng với lịch và thời tiết của ngày cần dự báo.

- **Dữ liệu:** Open Power System Data, 2015–2019, 43824 giờ: phụ tải (nguồn ENTSO-E), nhiệt độ và bức xạ mặt trời tổng hợp theo quốc gia. Phần fine-tuning dùng thêm số liệu cùng loại của 8 nước khác trong cùng bộ dữ liệu.
- **Chia tập theo thời gian:** train 2015–2017, validation 2018, test 2019. Tập test chỉ dùng ở bước cuối.
- **Chỉ số chính:** MAE (MW). Báo cáo kèm RMSE, MAPE, MASE, khoảng tin cậy bootstrap và kiểm định Diebold–Mariano.

Đây là bài toán hồi quy (dự báo một con số), nên không dùng accuracy, recall hay F1; các chỉ số trên đo mức lệch giữa dự báo và số thật.

## Kết quả chính trên tập test (năm 2019)

Mọi mô hình được huấn luyện trên 2015–2018 và dự báo 365 ngày của năm 2019. Khoảng tin cậy 95% của MAE tính bằng bootstrap theo khối 7 ngày.

| Mô hình | MAE (MW) | Khoảng tin cậy 95% | RMSE (MW) | MAPE (%) |
|---|---|---|---|---|
| **Ensemble (XGBoost + GRU fine-tuning)** | **522** | 473–576 | 726 | **0,97** |
| GRU fine-tuning (trung bình 3 seed) | 549 | 501–605 | 759 | 1,04 |
| GRU (trung bình 3 seed) | 611 | 562–670 | 839 | 1,16 |
| XGBoost | 623 | 559–684 | 866 | 1,15 |
| MLP (trung bình 3 seed) | 628 | 570–695 | 874 | 1,17 |
| LightGBM | 631 | 570–693 | 874 | 1,17 |
| Random Forest | 709 | 633–789 | 1017 | 1,31 |
| Ridge (mỗi giờ một mô hình) | 724 | 665–785 | 982 | 1,39 |
| TCN (trung bình 3 seed) | 790 | 709–874 | 1093 | 1,47 |
| Dự báo của đơn vị vận hành lưới (tham chiếu) | 918 | 858–980 | 1173 | 1,73 |
| Holt-Winters hai mùa | 1699 | 1494–1921 | 2427 | 3,17 |
| Naive: cùng giờ hôm qua | 3100 | 2891–3323 | 4531 | 5,88 |
| Naive: cùng giờ tuần trước | 3357 | 2830–3947 | 4639 | 6,10 |

Những điều rút ra:

- **Ensemble tốt nhất.** Trung bình cộng dự báo của XGBoost và GRU fine-tuning lệch trung bình dưới 1% so với phụ tải thật, thấp hơn naive 83%. Khác biệt với GRU fine-tuning đứng riêng có ý nghĩa ở mức 5% (p = 0,006) nhưng không qua ngưỡng Bonferroni; với mọi mô hình còn lại thì khác biệt rất rõ.
- **Fine-tuning là cải thiện lớn nhất trong các mạng nơ-ron.** GRU huấn luyện trước trên 8 nước rồi tinh chỉnh cho Pháp đạt 549 MW, so với 611 MW của GRU huấn luyện từ đầu. Tính từng lần huấn luyện riêng lẻ: 565 ± 3 so với 631 ± 31 MW.
- **Deep Learning và cây tăng cường ngang tầm.** GRU huấn luyện từ đầu, XGBoost, MLP và LightGBM nằm trong khoảng 611–631 MW và không khác nhau có ý nghĩa thống kê.
- **Kết quả ổn định.** Sai số trên test xấp xỉ sai số trên validation 2018 (ensemble: 522 so với 516 MW).
- **Đặc trưng và cách đặt bài toán quan trọng hơn tinh chỉnh.** Với LightGBM trên test: tham số mặc định đạt 980 MW; cho mô hình học mức chênh so với cùng giờ hôm qua thay vì học thẳng mức phụ tải thì còn 704 MW; tinh chỉnh bằng Optuna đưa về 631 MW.

**Lưu ý khi đọc bảng.** Các mô hình ở đây được dùng nhiệt độ thực đo của ngày cần dự báo và số đo phụ tải đến sát giờ ra dự báo; dự báo của đơn vị vận hành thì không. Khi bỏ nhóm thời tiết, sai số của LightGBM tăng lên 908 MW; khi số đo phụ tải trễ thêm 24 giờ, 907 MW; bỏ cả hai, 1699 MW. Vì vậy bảng trên không cho phép kết luận các mô hình này tốt hơn dự báo vận hành trong điều kiện thật.

## Học chuyển giao và fine-tuning

Mạng GRU được huấn luyện trước trên dữ liệu gộp của 8 nước (Áo, Bỉ, Đức, Tây Ban Nha, Ý, Hà Lan, Ba Lan, Bồ Đào Nha), mỗi nước chuẩn hóa riêng, rồi huấn luyện tiếp trên dữ liệu Pháp. Các số dưới đây đo trên validation 2018, một lần huấn luyện mỗi cấu hình.

| Cách huấn luyện GRU | MAE validation (MW) |
|---|---|
| Huấn luyện trước trên 8 nước, không fine-tuning (chưa thấy dữ liệu Pháp) | 2382 |
| Huấn luyện từ đầu trên dữ liệu Pháp | 571 |
| Fine-tuning: chỉ huấn luyện lớp đầu ra | 1324 |
| Fine-tuning: đóng băng encoder | 562 |
| Fine-tuning: learning rate nhỏ dần về phía đầu vào | 559 |
| **Fine-tuning: tinh chỉnh toàn bộ mạng** | **551** |

Khi Pháp có ít dữ liệu hơn:

| Dữ liệu Pháp | Huấn luyện từ đầu (MW) | Fine-tuning (MW) | Thay đổi |
|---|---|---|---|
| 1 tháng | 4523 | 5571 | +23% |
| 3 tháng | 1656 | 1192 | −28% |
| 12 tháng | 678 | 631 | −7% |
| 36 tháng (đầy đủ) | 571 | 551 | −3,5% |

- Từ 3 tháng trở lên, dữ liệu của nước đích càng ít thì huấn luyện trước càng có giá trị.
- Với 1 tháng (chỉ có tháng 12) cả hai cách đều hỏng: thống kê chuẩn hóa tính từ một tháng mùa đông lệch hẳn so với cả năm, và mạng chưa từng thấy thời tiết ấm.
- Một phần lợi thế của fine-tuning đến từ việc nó hội tụ nhanh hơn trong cùng ngân sách 50 epoch; bài không tách riêng được phần này với phần kiến thức học từ nước khác.

## Cài đặt

Cần Python 3.11 và Git. Các lệnh dưới đây chạy trong PowerShell trên Windows, là hệ điều hành duy nhất dự án đã được chạy thử.

```
git clone <đường dẫn repo>
cd <thư mục repo>
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126    # GPU NVIDIA; bỏ --index-url nếu chỉ có CPU
pip install -r requirements.txt
python -m pytest                # kiểm tra cài đặt, khoảng 10 giây
```

Trên Linux hoặc macOS, lệnh kích hoạt môi trường là `source .venv/bin/activate`. Trên Windows nên đặt dự án ở đường dẫn ngắn: cài PyTorch vào một thư mục quá sâu có thể vượt giới hạn 260 ký tự của đường dẫn.

**Dữ liệu.** File đã làm sạch `data/processed/fr_hourly_2015_2019.csv` có sẵn trong repo, nên test và trang demo chạy được ngay sau khi cài. Hai file gốc của Open Power System Data (khoảng 364 MB) không nằm trong repo: bước 1 tự tải chúng về `data/raw/` ở lần chạy đầu, và bước 7 cần chúng để lấy số liệu của 8 nước khác. Nếu máy chủ không kết nối được, tải tay hai file sau, đặt vào `data/raw/` và giữ nguyên tên file:

- https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv
- https://data.open-power-system-data.org/weather_data/2020-09-16/weather_data.csv

## Cách chạy

Dự án có hai bản của cùng một pipeline.

**Cách 1: mã nguồn chia file.** Mỗi bước là một file trong `src/`.

```
python main.py                  # chạy cả 9 bước, chế độ full
python main.py --mode fast      # chạy thử nhanh trong vài phút
python main.py --step ml        # chỉ chạy một bước
python main.py --from dl        # chạy từ một bước đến hết
```

Tên bước dùng cho `--step` và `--from`, theo thứ tự chạy: `data`, `eda`, `baselines`, `features`, `ml`, `dl`, `transfer`, `explain`, `evaluate`. Mỗi bước đọc kết quả của bước trước từ ổ đĩa, nên lần đầu phải chạy đủ theo thứ tự; sau đó chạy lại riêng từng bước được. Bảng số được ghi vào `artifacts/results/`, hình vào `artifacts/figures/`.

Chế độ full mất khoảng 100 phút trên laptop có GPU RTX 4070 (riêng bốn bước `ml`, `dl`, `transfer`, `evaluate` mất 28, 32, 16 và 21 phút). Máy tự ngủ giữa chừng sẽ làm lần chạy đứng lại, nên cần cắm sạc và tắt chế độ ngủ.

**Cách 2: một notebook duy nhất.** Mở `notebooks/stlf_france.ipynb` bằng VS Code (có extension Jupyter) hoặc Jupyter, chọn kernel là môi trường `.venv`, rồi chạy từ ô đầu đến ô cuối. Notebook tự chứa toàn bộ code, không import gì từ `src/`, và đã lưu sẵn kết quả của một lần chạy full nên đọc được mà không cần chạy lại.

Notebook được sinh tự động từ `src/` nên hai bản luôn là cùng một mã nguồn:

```
python build_notebook.py              # ghép lại notebook từ src/
python build_notebook.py --execute    # ghép rồi chạy toàn bộ, lưu kèm kết quả
```

Lệnh thứ nhất giữ nguyên kết quả đã chạy nếu chỉ lời dẫn thay đổi; nếu có ô lệnh nào đổi thì phải chạy lại bằng `--execute`.

Chế độ `full` tái lập kết quả ở trên (nên có GPU). Chế độ `fast` giảm số lần thử và số epoch để kiểm tra pipeline; kết quả của nó không dùng để báo cáo.

## Trang demo

```
streamlit run app.py
```

Trang mở trong trình duyệt. Ở cột bên trái chọn tập đánh giá (validation 2018 hoặc test 2019), năm bắt đầu huấn luyện, mô hình (Ridge, Random Forest, XGBoost, LightGBM, MLP, GRU), nhóm đặc trưng và vài siêu tham số, rồi bấm **Huấn luyện và đánh giá**. Trang hiện MAE, RMSE, MAPE, MASE, bảng so với naive và dự báo của đơn vị vận hành, đồ thị một tuần dự báo, sai số theo giờ trong ngày, và cho tải dự báo về dạng CSV. Mỗi lần chạy được ghi thêm một dòng vào bảng ở cuối trang để so các cấu hình với nhau. Thẻ thứ hai hiện kết quả đầy đủ đã lưu của pipeline.

Trang dùng file dữ liệu đã làm sạch có sẵn trong repo, nên không cần chạy pipeline trước. Mô hình Classic ML huấn luyện trong vài giây; mạng nơ-ron mất từ vài giây đến khoảng một phút tùy số epoch.

Trang demo huấn luyện một lần với cấu hình chọn tay, không tinh chỉnh siêu tham số và không lấy trung bình nhiều seed, nên số của nó thường kém hơn bảng kết quả chính.

## Cấu trúc thư mục

```
main.py               chạy cả pipeline hoặc một bước
build_notebook.py     ghép src/ thành notebook duy nhất
app.py                trang demo bằng Streamlit
src/
  config.py           cấu hình: đường dẫn, mốc chia tập, seed, ngân sách tính toán
  plots.py            kiểu biểu đồ, lưu hình và bảng
  metrics.py          chỉ số sai số, kiểm định Diebold–Mariano, bootstrap
  backtest.py         gốc dự báo, chia tập, cross-validation theo thời gian
  data.py             bước 1: tải, kiểm tra chất lượng, làm sạch
  eda.py              bước 2: khám phá dữ liệu
  baselines.py        bước 3: mô hình mốc
  features.py         bước 4: feature engineering
  ml.py               bước 5: Classic ML và tinh chỉnh siêu tham số
  dl.py               bước 6: Deep Learning
  transfer.py         bước 7: huấn luyện trước trên 8 nước và fine-tuning
  explain.py          bước 8: giải thích mô hình
  evaluate.py         bước 9: đánh giá trên tập test
tests/                test tự động
notebooks/            notebook chứa toàn bộ pipeline
data/raw/             dữ liệu gốc tải về (không nằm trong repo)
data/processed/       dữ liệu đã làm sạch
artifacts/results/    bảng kết quả, siêu tham số tốt nhất
artifacts/figures/    hình
```

Trong mỗi file bước, hàm và lớp nằm ở phần trên, phần chạy nằm trong `if __name__ == "__main__":` ở phần dưới.

## Pipeline

| Bước | File | Nội dung |
|---|---|---|
| 1 | `data.py` | Tải dữ liệu; phát hiện giờ thiếu, "giá trị kẹt" (trùng khít giờ trước) và giá trị do nguồn nội suy; điền bằng quy tắc chỉ dùng quá khứ |
| 2 | `eda.py` | Chu kỳ ngày, tuần, năm; ngày lễ; quan hệ với nhiệt độ; tự tương quan |
| 3 | `baselines.py` | Naive theo mùa, Holt-Winters hai mùa, dự báo của đơn vị vận hành lưới |
| 4 | `features.py` | 48 đặc trưng trong 5 nhóm (lịch, ngày lễ, phụ tải trễ, thống kê tại gốc dự báo, thời tiết); kiểm tra rò rỉ |
| 5 | `ml.py` | Ridge, Random Forest, XGBoost, LightGBM; cross-validation cửa sổ mở rộng; Optuna |
| 6 | `dl.py` | MLP, GRU, TCN bằng PyTorch; early stopping, giảm learning rate, cắt gradient, nhiều seed |
| 7 | `transfer.py` | Huấn luyện trước trên 8 nước; bốn chiến lược fine-tuning; thí nghiệm khi nước đích có ít dữ liệu |
| 8 | `explain.py` | SHAP, permutation importance, Integrated Gradients |
| 9 | `evaluate.py` | Huấn luyện lần cuối trên 2015–2018; bảng kết quả, kiểm định, phân tích sai số, ablation |

## Chống rò rỉ dữ liệu

Chuỗi thời gian rất dễ để thông tin tương lai lọt vào huấn luyện. Dự án xử lý ở năm chỗ:

- **Đặc trưng:** mọi đặc trưng lấy từ phụ tải chỉ dùng giá trị trước thời điểm ra dự báo. Hàm `check_no_leakage` kiểm tra bằng thực nghiệm: làm nhiễu phụ tải từ thời điểm ra dự báo trở đi, đặc trưng của ngày đó không được đổi.
- **Làm sạch:** giá trị thiếu được điền bằng quy tắc chỉ dùng quá khứ, không nội suy qua hai đầu.
- **Chia dữ liệu:** không xáo trộn ngẫu nhiên; cross-validation luôn huấn luyện trên quá khứ và kiểm định trên tương lai.
- **Chuẩn hóa:** trung bình và độ lệch chuẩn chỉ tính trên dữ liệu huấn luyện.
- **Huấn luyện trước:** các nước nguồn chỉ dùng dữ liệu của cùng giai đoạn huấn luyện như Pháp; năm validation và năm test của mọi nước đều không được dùng.

## Kiểm thử

```
python -m pytest
```

- `tests/test_pipeline.py`: 39 test trên dữ liệu giả lập, chạy trong vài giây. Kiểm tra không rò rỉ đặc trưng (kể cả cài rò rỉ cố ý để chắc phép thử bắt được), điền thiếu chỉ dùng quá khứ, chỉ số tính đúng theo ví dụ tính tay, kiểm định Diebold–Mariano, bootstrap, tích chập của TCN không nhìn tương lai, tính đầy đủ của Integrated Gradients, và các lớp bị đóng băng khi fine-tuning không đổi.
- `tests/test_app.py`: 3 test mở trang demo, bấm nút huấn luyện như người dùng và kiểm tra trang hiện đủ chỉ số, không cần trình duyệt.
- `tests/test_results.py`: 13 test tính lại kết quả đã lưu bằng numpy thuần, độc lập với mã đánh giá: mọi mô hình được chấm trên cùng tập giờ, giá trị thật khớp dữ liệu đã làm sạch, ensemble đúng là trung bình của hai thành viên, p-value tính lại khớp. Các test này cần kết quả của một lần chạy pipeline; nếu chưa có thì tự bỏ qua.

## Hạn chế

- **Thời tiết thực đo thay cho dự báo thời tiết.** Mô hình dùng nhiệt độ thực đo của ngày cần dự báo, trong khi vận hành thật chỉ có bản tin dự báo. Kết quả vì thế lạc quan hơn thực tế. Bước 9 có đo mức sai số khi bỏ hẳn thời tiết.
- **Dự báo của đơn vị vận hành chỉ là mốc tham chiếu.** Nó được lập sớm hơn và không có thời tiết thực đo, nên việc các mô hình ở đây có sai số thấp hơn không có nghĩa là chúng tốt hơn trong điều kiện vận hành.
- **Thời điểm ra dự báo.** Bài giả định số đo phụ tải có ngay đến 22:00 UTC của ngày hôm trước. Bước 9 có đo mức sai số khi số đo trễ thêm 24 giờ.
- **Tập test không còn là lần nhìn đầu tiên.** Một phiên bản trước của pipeline đã được đánh giá trên năm 2019 (ensemble khi đó đạt 567 MW). Những thay đổi sau đó (năm đặc trưng mới, không gian tìm kiếm rộng hơn, fine-tuning) đều được chọn bằng validation và cross-validation, không bằng test.
- **Ngân sách huấn luyện mạng nơ-ron.** Mỗi mạng được huấn luyện tối đa 50 epoch, mỗi cuộc tìm siêu tham số có 10 lần thử. Với GRU huấn luyện từ đầu, hai trong ba seed chạm sát trần 50 epoch và một seed dừng sớm ở mức kém; GRU huấn luyện từ đầu vì thế có thể bị đánh giá thấp hơn khả năng thật.
- **Một quốc gia, một năm test.** Kết quả chưa được kiểm chứng trên nước khác hay giai đoạn bất thường như năm 2020.
- **Chất lượng dữ liệu.** Pipeline chỉ đánh dấu được những giờ có dấu hiệu khách quan (thiếu, trùng khít giờ trước, giá trị lẻ do nội suy). Nếu nguồn đã sửa một giờ nào đó mà không để lại dấu vết thì không nhận ra được.

## Nguồn dữ liệu

- Open Power System Data. 2020. *Data Package Time series*. Version 2020-10-06. https://doi.org/10.25832/time_series/2020-10-06. Dữ liệu gốc từ ENTSO-E Transparency.
- Open Power System Data. 2020. *Data Package Weather Data*. Version 2020-09-16. https://doi.org/10.25832/weather_data/2020-09-16. Nhiệt độ và bức xạ là trung bình có trọng số dân số trong từng quốc gia, tổng hợp bởi Renewables.ninja từ bộ tái phân tích NASA MERRA-2.

Điều khoản sử dụng: xem README đi kèm từng gói dữ liệu tại các đường dẫn trên.
