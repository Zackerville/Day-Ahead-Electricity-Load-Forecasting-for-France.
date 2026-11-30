"""Bước 5 - Classic ML và tinh chỉnh siêu tham số.

Bốn mô hình, từ đơn giản đến phức tạp:

- **Ridge**: hồi quy tuyến tính có điều chuẩn, mỗi bước dự báo một mô hình riêng;
- **Random Forest**: trung bình của nhiều cây độc lập (bagging);
- **XGBoost**, **LightGBM**: cây tăng cường (boosting), mỗi cây sửa sai cho các cây trước.

Với mô hình cây, biến mục tiêu có thể là mức phụ tải hoặc mức CHÊNH so với cùng giờ
hôm qua; lựa chọn này được coi là một siêu tham số của pipeline.

Siêu tham số được chọn bằng cross-validation cửa sổ mở rộng theo thời gian trong
2015-2018, với ba chiến lược để so sánh: tham số mặc định, tìm kiếm ngẫu nhiên, và
tối ưu Bayes (thuật toán TPE của Optuna, có cắt sớm các lần thử kém).
"""

import time

import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src.backtest import MODEL_LABELS, cv_folds, forecast_frame, load_predictions, save_predictions
from src.config import CFG, Config
from src.data import load_processed
from src.features import ADDED_FEATURES, all_features, build_features, usable_rows
from src.metrics import mae, score_table
from src.plots import BLUE, FIG_W, ORANGE, load_json, plt, save_fig, save_json, save_table, show_table

optuna.logging.set_verbosity(optuna.logging.WARNING)

ML_MODELS = ["ridge", "rf", "xgb", "lgbm"]

# %% Mô hình tuyến tính: tiền xử lý và một mô hình cho mỗi bước dự báo

# Các cột lịch dạng số nguyên không có quan hệ tuyến tính với phụ tải (23 giờ không "lớn
# hơn" 0 giờ) nên không đưa thẳng vào mô hình tuyến tính; đã có cặp sin/cos và one-hot thay thế.
RAW_CALENDAR = ["horizon", "hour", "dow", "month", "doy", "hour_sin", "hour_cos"]


def linear_pipeline(alpha: float, columns: list[str]) -> Pipeline:
    """Tiền xử lý cho mô hình tuyến tính, gói chung với mô hình trong một Pipeline.

    - thứ trong tuần được mã hóa one-hot (7 cột 0/1);
    - các cột số được chuẩn hóa về trung bình 0, độ lệch chuẩn 1, để hệ số điều chuẩn
      ``alpha`` phạt mọi đặc trưng như nhau.

    Vì nằm trong Pipeline, bộ chuẩn hóa chỉ học trung bình và độ lệch chuẩn từ dữ liệu
    được ``fit``, không bao giờ nhìn thấy dữ liệu kiểm định.
    """
    numeric = [c for c in columns if c not in RAW_CALENDAR]
    preprocess = ColumnTransformer(
        [
            ("dow", OneHotEncoder(handle_unknown="ignore"), ["dow"]),
            ("numeric", StandardScaler(), numeric),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("ridge", Ridge(alpha=alpha))])


class PerHorizonRidge(BaseEstimator, RegressorMixin):
    """24 mô hình Ridge, mỗi bước dự báo ``h = 1..24`` một mô hình.

    Một mô hình tuyến tính duy nhất buộc mọi giờ dùng chung hệ số, trong khi tác động
    của nhiệt độ lúc 3 giờ sáng khác hẳn lúc 19 giờ. Tách theo bước dự báo cho phép mỗi
    giờ có bộ hệ số riêng mà mô hình vẫn tuyến tính và dễ diễn giải.
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y, dtype=float)
        self.models_ = {}
        for horizon, rows in X.groupby("horizon").indices.items():
            self.models_[horizon] = linear_pipeline(self.alpha, list(X.columns)).fit(X.iloc[rows], y[rows])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        prediction = np.empty(len(X))
        for horizon, rows in X.groupby("horizon").indices.items():
            prediction[rows] = self.models_[horizon].predict(X.iloc[rows])
        return prediction


# %% Mô hình cây: học mức chênh so với hôm qua


class AnchoredRegressor(BaseEstimator, RegressorMixin):
    """Bọc một mô hình để nó học mức CHÊNH so với một cột mốc thay vì học thẳng mức phụ tải.

    Cột mốc mặc định là phụ tải cùng giờ của ngày gần nhất đã biết (``load_lag24``)::

        huấn luyện:  mô hình học   y - mốc
        dự báo:      trả về        mốc + mô hình(X)

    Lý do: mô hình cây dự báo bằng trung bình của các lá nên không ngoại suy được ra
    ngoài khoảng giá trị đã thấy, và phải dùng rất nhiều lần chia để xấp xỉ một quan hệ
    gần tuyến tính như "hôm nay xấp xỉ hôm qua". Khi mốc đã gánh phần đó, cây chỉ còn
    phải học vì sao hôm nay khác hôm qua (thời tiết đổi, ngày nghỉ, ...).
    """

    def __init__(self, model, anchor: str | None = None):
        self.model = model
        self.anchor = anchor

    def fit(self, X: pd.DataFrame, y):
        self.anchor_ = self.anchor or next(c for c in X.columns if c.startswith("load_lag"))
        self.model_ = clone(self.model).fit(X, np.asarray(y, dtype=float) - X[self.anchor_].to_numpy())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X) + X[self.anchor_].to_numpy()


# %% Khởi tạo mô hình và không gian tìm kiếm


def make_model(name: str, params: dict, cfg: Config = CFG):
    """Tạo mô hình theo tên với bộ siêu tham số ``params`` (rỗng nghĩa là dùng mặc định của thư viện).

    Khóa ``target`` trong ``params`` không phải tham số của thư viện mà của pipeline:
    ``"level"`` (mặc định) học thẳng mức phụ tải, ``"diff"`` học mức chênh so với hôm qua.
    """
    params = dict(params)
    target = params.pop("target", "level")
    if name == "ridge":
        return PerHorizonRidge(**params)
    if name == "rf":
        model = RandomForestRegressor(n_estimators=150, n_jobs=cfg.n_jobs, random_state=cfg.seed, **params)
    elif name == "xgb":
        model = XGBRegressor(tree_method="hist", n_jobs=cfg.n_jobs, random_state=cfg.seed, **params)
    elif name == "lgbm":
        model = LGBMRegressor(subsample_freq=1, n_jobs=cfg.n_jobs, random_state=cfg.seed, verbose=-1, **params)
    else:
        raise ValueError(f"Không có mô hình tên {name!r}")
    return AnchoredRegressor(model) if target == "diff" else model


def suggest_params(name: str, trial: optuna.Trial) -> dict:
    """Không gian tìm kiếm siêu tham số của từng mô hình.

    Tham số trải trên nhiều bậc độ lớn (tốc độ học, hệ số điều chuẩn) được lấy mẫu theo
    thang log để 0,01 và 0,1 có cơ hội ngang nhau. Biên của các khoảng đã được nới một lần,
    sau khi lượt tìm kiếm đầu cho tham số tốt nhất nằm sát biên (số cây, tỷ lệ lấy mẫu cột).
    """
    if name == "ridge":
        return {"alpha": trial.suggest_float("alpha", 1e-2, 1e3, log=True)}
    target = trial.suggest_categorical("target", ["level", "diff"])
    if name == "rf":
        return {
            "target": target,
            "max_depth": trial.suggest_int("max_depth", 8, 30),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
            "max_features": trial.suggest_float("max_features", 0.2, 1.0),
        }
    if name == "xgb":
        return {
            "target": target,
            "n_estimators": trial.suggest_int("n_estimators", 300, 3000, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 100.0, log=True),
        }
    if name == "lgbm":
        return {
            "target": target,
            "n_estimators": trial.suggest_int("n_estimators", 300, 3000, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 127, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 2, 300, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "objective": trial.suggest_categorical("objective", ["l2", "l1"]),
        }
    raise ValueError(f"Không có mô hình tên {name!r}")


# %% Cross-validation theo thời gian và tinh chỉnh


def cv_mae(name: str, params: dict, frame: pd.DataFrame, features: list[str], cfg: Config = CFG, trial: optuna.Trial | None = None) -> tuple[float, list[float]]:
    """MAE trung bình qua các fold cửa sổ mở rộng; trả về ``(trung bình, MAE từng fold)``.

    Nếu có ``trial``, báo kết quả sau mỗi fold để Optuna dừng sớm những lần thử đang
    kém hơn hẳn mức trung vị của các lần thử trước (cắt tỉa).
    """
    usable = usable_rows(frame, features).to_numpy()
    fold_scores = []
    for step, (train_mask, val_mask) in enumerate(cv_folds(frame.index, cfg)):
        train, val = frame[train_mask & usable], frame[val_mask & usable]
        model = make_model(name, params, cfg).fit(train[features], train["y"])
        fold_scores.append(mae(val["y"], model.predict(val[features])))
        if trial is not None:
            trial.report(float(np.mean(fold_scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return float(np.mean(fold_scores)), fold_scores


def tune(name: str, frame: pd.DataFrame, features: list[str], n_trials: int, cfg: Config = CFG, strategy: str = "tpe") -> optuna.Study:
    """Tìm siêu tham số bằng Optuna.

    ``strategy="tpe"``: tối ưu Bayes (Tree-structured Parzen Estimator), dùng kết quả
    các lần thử trước để chọn vùng hứa hẹn, kèm cắt tỉa theo trung vị. Năm lần thử đầu
    là ngẫu nhiên để TPE có dữ liệu ban đầu (mặc định của Optuna là 10, quá nhiều so
    với ngân sách vài chục lần thử ở đây).
    ``strategy="random"``: lấy mẫu ngẫu nhiên trong cùng không gian, không cắt tỉa;
    dùng làm đối chứng với cùng số lần thử.
    """
    if strategy == "tpe":
        sampler = optuna.samplers.TPESampler(seed=cfg.seed, n_startup_trials=5)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
    else:
        sampler = optuna.samplers.RandomSampler(seed=cfg.seed)
        pruner = optuna.pruners.NopPruner()
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    study.optimize(lambda trial: cv_mae(name, suggest_params(name, trial), frame, features, cfg, trial)[0], n_trials=n_trials)
    return study


def best_so_far(study: optuna.Study) -> pd.Series:
    """Giá trị tốt nhất đạt được tính đến từng lần thử (chỉ tính lần thử chạy trọn vẹn)."""
    values = [t.value if t.state == optuna.trial.TrialState.COMPLETE else np.nan for t in study.trials]
    return pd.Series(values, index=range(1, len(values) + 1)).cummin().ffill()


def fit_predict(name: str, params: dict, frame: pd.DataFrame, features: list[str], train_mask, predict_mask, cfg: Config = CFG):
    """Huấn luyện trên các dòng ``train_mask`` rồi dự báo cho các dòng ``predict_mask``; trả về ``(dự báo, mô hình)``."""
    train = frame[np.asarray(train_mask) & usable_rows(frame, features).to_numpy()]
    model = make_model(name, params, cfg).fit(train[features], train["y"])
    return model.predict(frame.loc[np.asarray(predict_mask), features]), model


if __name__ == "__main__":
    # %% [markdown]
    # ### 5.1 Cross-validation theo thời gian
    #
    # Dữ liệu chuỗi thời gian không được xáo trộn rồi chia k-fold: làm vậy mô hình được học
    # từ tương lai để đoán quá khứ. Ở đây mỗi fold huấn luyện trên toàn bộ quá khứ và kiểm
    # định trên nửa năm kế tiếp.

    # %%
    data = load_processed(CFG)
    frame, groups = build_features(data, CFG)
    features = all_features(groups)
    usable = usable_rows(frame, features).to_numpy()
    fold_table = pd.DataFrame(
        [
            {
                "huấn luyện đến": frame.index[train_mask][-1].strftime("%Y-%m-%d %H:%M"),
                "kiểm định từ": frame.index[val_mask][0].strftime("%Y-%m-%d %H:%M"),
                "kiểm định đến": frame.index[val_mask][-1].strftime("%Y-%m-%d %H:%M"),
                "số dòng huấn luyện": int((train_mask & usable).sum()),
                "số dòng kiểm định": int((val_mask & usable).sum()),
            }
            for train_mask, val_mask in cv_folds(frame.index, CFG)
        ],
        index=pd.Index(range(1, len(CFG.cv_cuts) + 1), name="fold"),
    )
    show_table(fold_table, "Các fold cửa sổ mở rộng")

    # %% [markdown]
    # ### 5.2 Mốc: tham số mặc định của thư viện

    # %%
    results = {}
    for name in ML_MODELS:
        started = time.perf_counter()
        default_mae, default_folds = cv_mae(name, {}, frame, features, CFG)
        results[name] = {"default_cv_mae": default_mae, "default_fold_mae": default_folds}
        print(f"{MODEL_LABELS[name]:14s} mặc định: MAE CV = {default_mae:7.1f} MW  ({time.perf_counter() - started:.0f} giây)")

    # %% [markdown]
    # Trước khi tinh chỉnh, thử một thay đổi của pipeline cho ba mô hình cây: giữ nguyên tham
    # số mặc định nhưng cho mô hình học mức chênh so với cùng giờ hôm qua thay vì học thẳng
    # mức phụ tải.

    # %%
    for name in ("rf", "xgb", "lgbm"):
        results[name]["default_diff_cv_mae"] = cv_mae(name, {"target": "diff"}, frame, features, CFG)[0]
        change = 100 * (results[name]["default_diff_cv_mae"] / results[name]["default_cv_mae"] - 1)
        print(f"{MODEL_LABELS[name]:14s} mặc định, học mức chênh: MAE CV = {results[name]['default_diff_cv_mae']:7.1f} MW  ({change:+.1f}% so với học thẳng mức phụ tải)")

    # %% [markdown]
    # Thay đổi thứ hai là ở bộ đặc trưng. Trong những ngày các mô hình sai nhiều nhất của năm
    # 2018 có đợt rét cuối tháng 2 và đợt nóng đầu tháng 8, tức những lúc thời tiết đổi nhanh
    # so với hôm trước. Vì vậy một số đặc trưng ứng viên đã được thử bằng cross-validation, và
    # năm đặc trưng giảm được sai số ở cả ba loại mô hình được đưa vào bước 4: mức thay đổi so
    # với hôm trước của độ-ngày sưởi, độ-ngày làm mát, nhiệt độ có quán tính và bức xạ, cùng cờ
    # giờ mùa hè. Ô dưới đo lại đóng góp của chúng: bỏ năm cột đó ra, giữ nguyên mọi thứ khác
    # (tham số mặc định; mô hình cây học mức chênh).

    # %%
    without_added = [column for column in features if column not in ADDED_FEATURES]
    added_rows = {}
    for name, params, key in (("ridge", {}, "default_cv_mae"), ("xgb", {"target": "diff"}, "default_diff_cv_mae"), ("lgbm", {"target": "diff"}, "default_diff_cv_mae")):
        before, after = cv_mae(name, params, frame, without_added, CFG)[0], results[name][key]
        added_rows[MODEL_LABELS[name]] = {f"{len(without_added)} đặc trưng cũ": before, f"{len(features)} đặc trưng": after, "thay đổi (%)": 100 * (after / before - 1)}
    added_table = pd.DataFrame(added_rows).T
    show_table(added_table, "MAE cross-validation (MW) trước và sau khi thêm năm đặc trưng", digits=1)
    save_table(added_table, "05_added_features")

    # %% [markdown]
    # ### 5.3 Tinh chỉnh bằng Optuna
    #
    # Mỗi mô hình được tối ưu bằng TPE. Với mô hình cây, cách chọn biến mục tiêu (mức hay
    # mức chênh) nằm trong không gian tìm kiếm như mọi siêu tham số khác. Riêng LightGBM chạy
    # thêm tìm kiếm ngẫu nhiên với cùng số lần thử, để so hai chiến lược trên cùng ngân sách.

    # %%
    budget = CFG.budget
    n_trials = {"ridge": budget.n_trials_ridge, "rf": budget.n_trials_rf, "xgb": budget.n_trials_xgb, "lgbm": budget.n_trials_lgbm}
    studies = {}
    for name in ML_MODELS:
        started = time.perf_counter()
        studies[name] = tune(name, frame, features, n_trials[name], CFG, strategy="tpe")
        pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in studies[name].trials)
        results[name].update(
            best_cv_mae=studies[name].best_value,
            params=studies[name].best_params,
            n_trials=n_trials[name],
            n_pruned=pruned,
            tuning_seconds=time.perf_counter() - started,
        )
        print(f"{MODEL_LABELS[name]:14s} TPE {n_trials[name]:3d} lần thử ({pruned} bị cắt sớm): MAE CV = {studies[name].best_value:7.1f} MW  ({time.perf_counter() - started:.0f} giây)")

    started = time.perf_counter()
    random_study = tune("lgbm", frame, features, n_trials["lgbm"], CFG, strategy="random")
    results["lgbm"].update(random_cv_mae=random_study.best_value, random_seconds=time.perf_counter() - started)
    print(f"{'LightGBM':14s} ngẫu nhiên {n_trials['lgbm']} lần thử: MAE CV = {random_study.best_value:7.1f} MW  ({time.perf_counter() - started:.0f} giây)")
    save_json(results, "05_ml_tuning")

    # %%
    tuning_table = pd.DataFrame(
        {
            "mặc định": {n: results[n]["default_cv_mae"] for n in ML_MODELS},
            "mặc định, học mức chênh": {n: results[n]["default_diff_cv_mae"] for n in ("rf", "xgb", "lgbm")},
            "tìm ngẫu nhiên": {"lgbm": results["lgbm"]["random_cv_mae"]},
            "TPE": {n: results[n]["best_cv_mae"] for n in ML_MODELS},
        }
    ).loc[ML_MODELS]
    tuning_table["cải thiện so với mặc định (%)"] = 100 * (1 - tuning_table["TPE"] / tuning_table["mặc định"])
    show_table(tuning_table.rename(index=MODEL_LABELS), "MAE cross-validation (MW) theo chiến lược chọn siêu tham số", digits=1)
    save_table(tuning_table, "05_tuning_comparison")
    print()
    print("Siêu tham số tốt nhất:")
    for name in ML_MODELS:
        chosen = ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in results[name]["params"].items())
        print(f"  {MODEL_LABELS[name]:14s} {chosen}")

    # %% [markdown]
    # Bốn điều rút ra từ bảng:
    #
    # - **Cách đặt bài toán quan trọng hơn tinh chỉnh.** Chỉ cần cho mô hình cây học mức chênh
    #   so với hôm qua, vẫn giữ tham số mặc định, sai số đã giảm 28-36%. Tinh chỉnh giảm thêm
    #   khoảng 11% với XGBoost và LightGBM, và khoảng 3% với Random Forest.
    # - **Ridge gần như không hưởng lợi từ tinh chỉnh** (dưới 1%): mô hình chỉ có một siêu tham
    #   số và kết quả ít nhạy với nó.
    # - **TPE nhỉnh hơn tìm ngẫu nhiên** với cùng 40 lần thử (651 so với 658 MW). Mỗi chiến
    #   lược mới chạy một lần, nên chênh lệch khoảng 1% này chưa đủ để kết luận chắc chắn. Ở
    #   lần chạy này TPE cũng không nhanh hơn, dù có cắt sớm các lần thử kém.
    # - **Tham số tốt nhất của XGBoost vẫn nằm sát biên** của không gian tìm kiếm (tốc độ học
    #   gần mức thấp nhất, số cây gần mức cao nhất). Nhiều cây hơn với tốc độ học nhỏ hơn có
    #   thể còn giảm sai số thêm chút ít, đổi lại thời gian huấn luyện tăng; bài dừng ở đây.

    # %% [markdown]
    # Hai hình dưới đây là của LightGBM: (trái) kết quả tốt nhất đạt được sau từng lần thử
    # của hai chiến lược; (phải) siêu tham số nào ảnh hưởng nhiều nhất đến kết quả. Độ quan
    # trọng được tính từ các lần thử ngẫu nhiên, vì chúng phủ đều không gian tìm kiếm và
    # không lần nào bị cắt sớm; các lần thử của TPE thì dồn về vùng tốt nên không còn đủ
    # khác biệt để đo.

    # %%
    fig, (left, right) = plt.subplots(1, 2, figsize=(FIG_W, 2.9), width_ratios=[1.25, 1])
    for study, color, label in ((random_study, BLUE, "Tìm ngẫu nhiên"), (studies["lgbm"], ORANGE, "TPE (Optuna)")):
        curve = best_so_far(study)
        left.plot(curve.index, curve.values, color=color, label=label, drawstyle="steps-post")
    left.axhline(results["lgbm"]["default_cv_mae"], color="#666666", linewidth=0.8)
    left.annotate("mặc định", (1, results["lgbm"]["default_cv_mae"]), xytext=(2, 3), textcoords="offset points", fontsize=7.5, color="#666666")
    left.set_xlabel("Số lần thử")
    left.xaxis.get_major_locator().set_params(integer=True)
    left.set_ylabel("MAE CV tốt nhất (MW)")
    left.set_title("Tiến trình tìm kiếm")
    left.legend()
    importance = pd.Series(optuna.importance.get_param_importances(random_study)).sort_values()
    right.barh(importance.index, importance.values, color=BLUE, height=0.55)
    right.set_xlabel("Độ quan trọng (tổng bằng 1)")
    right.set_title("Siêu tham số quan trọng")
    right.grid(axis="y", visible=False)
    fig.tight_layout()
    save_fig(fig, "05_tuning_lgbm")

    # %% [markdown]
    # ### 5.4 Kết quả trên validation
    #
    # Với siêu tham số đã chọn, mỗi mô hình được huấn luyện trên 2015-2017 và dự báo năm 2018.
    # Tập test (2019) vẫn chưa được động tới.

    # %%
    scale = load_json("03_baseline_params")["mase_scale"]
    is_train, is_val = frame["split"] == "train", frame["split"] == "val"
    val_times = frame.index[is_val]
    for name in ML_MODELS:
        prediction, _ = fit_predict(name, results[name]["params"], frame, features, is_train, is_val, CFG)
        save_predictions(forecast_frame(name, val_times, prediction, data), "val")
    val_scores = score_table(load_predictions("val", CFG, ["naive_24h", "naive_168h", "holt_winters", "tso", *ML_MODELS]), scale)
    show_table(val_scores.rename(index=MODEL_LABELS), "Validation (2018)")
    save_table(val_scores, "05_ml_val")
