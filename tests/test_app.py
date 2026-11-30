"""Chạy thử trang demo ``app.py`` bằng bộ kiểm thử của Streamlit (không cần mở trình duyệt).

Test bấm nút huấn luyện như người dùng rồi kiểm tra trang không báo lỗi và hiện đủ chỉ số.
Cần Streamlit và file dữ liệu đã làm sạch của bước 1; thiếu một trong hai thì tự bỏ qua.
"""

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from src.config import CFG

pytestmark = pytest.mark.skipif(not CFG.processed_path.exists(), reason="chưa có dữ liệu đã làm sạch của bước 1")
APP = str(CFG.root / "app.py")


def test_app_opens_without_error():
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    assert len(app.metric) == 0  # chưa bấm nút thì chưa có kết quả


def test_app_trains_ridge_and_shows_metrics():
    app = AppTest.from_file(APP, default_timeout=300).run()
    app.selectbox(key="model").set_value("ridge").run()
    app.button(key="run").click().run()
    assert not app.exception
    assert len(app.metric) == 4  # MAE, RMSE, MAPE, MASE
    scores = app.session_state["result"]["scores"]
    assert 400 < scores["MAE"] < 1000  # Ridge trên validation 2018 nằm quanh 700 MW
    assert len(app.session_state["history"]) == 1


def test_app_refuses_a_configuration_that_cannot_run():
    app = AppTest.from_file(APP, default_timeout=120).run()
    app.selectbox(key="model").set_value("ridge").run()
    app.multiselect(key="groups").set_value(["lag", "weather"]).run()  # thiếu nhóm lịch mà Ridge cần
    app.button(key="run").click().run()
    assert not app.exception
    assert len(app.warning) == 1 and "result" not in app.session_state
