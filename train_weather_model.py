"""Analyze weather history, compare baselines, tune, evaluate, and save a model."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from weather_ml import FEATURE_COLUMNS, NUMERIC_FEATURES, MODEL_PATH, METRICS_PATH

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "weather_forecast_daily.csv"
CLEAN_DATA_PATH = ROOT / "data" / "clean_data.csv"
REPORTS_DIR = ROOT / "reports"
TARGET = "target_temperature_2m_max"


def make_pipeline(n_estimators: int, min_samples_leaf: int, max_features: float, max_depth):
    preprocessing = ColumnTransformer(
        transformers=[
            ("weather_code", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["weather_code"]),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        max_depth=max_depth,
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline([("preprocess", preprocessing), ("model", model)])


def prepare_data() -> tuple[pd.DataFrame, dict]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy {DATA_PATH}. Chạy `python prepare_weather_data.py` trước.")
    data = pd.read_csv(DATA_PATH, parse_dates=["date", "target_date"])
    source_rows = len(data)
    missing_before = data.isna().sum().to_dict()
    numeric = [
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "weather_code",
        "wind_speed_10m_max",
        "latitude",
        "longitude",
        TARGET,
    ]
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="coerce")
    data = data.dropna(subset=numeric + ["date", "target_date"]).copy()
    data = data.sort_values(["date", "city"]).reset_index(drop=True)
    data["weather_code"] = data["weather_code"].round().astype(int).astype(str)
    day_angle = 2 * np.pi * data["date"].dt.day_of_year / 365.25
    data["day_sin"] = np.sin(day_angle)
    data["day_cos"] = np.cos(day_angle)
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURE_COLUMNS + [TARGET])
    CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(CLEAN_DATA_PATH, index=False, date_format="%Y-%m-%d")
    summary = {
        "source_rows": int(source_rows),
        "rows_after_preprocessing": int(len(data)),
        "cities": int(data["city"].nunique()),
        "date_start": data["date"].min().strftime("%Y-%m-%d"),
        "date_end": data["date"].max().strftime("%Y-%m-%d"),
        "target_date_start": data["target_date"].min().strftime("%Y-%m-%d"),
        "target_date_end": data["target_date"].max().strftime("%Y-%m-%d"),
        "missing_values_before_cleaning": {key: int(value) for key, value in missing_before.items() if value},
        "features": FEATURE_COLUMNS,
        "target": TARGET,
        "preprocessing": [
            "parse dates and sort each daily series",
            "remove rows with missing input or next-day target",
            "encode WMO weather codes with OneHotEncoder(handle_unknown=ignore)",
            "represent day-of-year with sine and cosine",
        ],
    }
    print(f"Saved cleaned dataset: {CLEAN_DATA_PATH} ({len(data):,} rows)")
    return data, summary


def save_data_analysis(data: pd.DataFrame, summary: dict) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].hist(data[TARGET], bins=36, color="#1683c4", alpha=.88, edgecolor="white")
    axes[0].set(title="Phân bố nhiệt độ cao ngày kế tiếp", xlabel="Nhiệt độ (°C)", ylabel="Số ngày")
    city_means = data.groupby("city")[TARGET].mean().sort_values()
    axes[1].barh(city_means.index, city_means.values, color="#29a3e0")
    axes[1].set(title="Nhiệt độ cao trung bình theo thành phố", xlabel="Nhiệt độ (°C)")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "weather_data_overview.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    correlation_columns = [
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "wind_speed_10m_max",
        "latitude",
        "longitude",
        TARGET,
    ]
    corr = data[correlation_columns].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(corr, cmap="Blues", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.columns)), corr.columns)
    for row in range(len(corr.columns)):
        for col in range(len(corr.columns)):
            ax.text(col, row, f"{corr.iloc[row, col]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Tương quan giữa biến số và mục tiêu")
    fig.colorbar(image, ax=ax, shrink=.8, label="Pearson r")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "weather_feature_correlation.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    summary["target_statistics"] = {
        "mean_c": float(data[TARGET].mean()),
        "std_c": float(data[TARGET].std()),
        "min_c": float(data[TARGET].min()),
        "max_c": float(data[TARGET].max()),
    }


def main() -> None:
    data, summary = prepare_data()
    save_data_analysis(data, summary)

    train = data[data["target_date"] < "2024-01-01"]
    validation = data[(data["target_date"] >= "2024-01-01") & (data["target_date"] < "2025-01-01")]
    test = data[data["target_date"] >= "2025-01-01"]
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("Cần dữ liệu huấn luyện trước 2024, validation năm 2024 và test từ 2025.")

    x_train, y_train = train[FEATURE_COLUMNS], train[TARGET]
    x_validation, y_validation = validation[FEATURE_COLUMNS], validation[TARGET]
    x_test, y_test = test[FEATURE_COLUMNS], test[TARGET]
    candidates = [
        {"n_estimators": 100, "min_samples_leaf": 2, "max_features": 1.0, "max_depth": None},
        {"n_estimators": 160, "min_samples_leaf": 4, "max_features": .85, "max_depth": None},
        {"n_estimators": 200, "min_samples_leaf": 5, "max_features": .8, "max_depth": 22},
        {"n_estimators": 160, "min_samples_leaf": 2, "max_features": .7, "max_depth": 28},
    ]
    tuning_results = []
    best_config = None
    best_validation_mae = float("inf")
    print(f"Training: {len(train):,} | Validation: {len(validation):,} | Test: {len(test):,}")
    for config in candidates:
        pipeline = make_pipeline(**config)
        pipeline.fit(x_train, y_train)
        prediction = pipeline.predict(x_validation)
        score = float(mean_absolute_error(y_validation, prediction))
        tuning_results.append({**config, "validation_mae_c": score})
        print(f"{config} -> validation MAE {score:.3f}°C")
        if score < best_validation_mae:
            best_config, best_validation_mae = config, score

    # Final holdout remains untouched while selecting hyperparameters.
    training_and_validation = data[data["target_date"] < "2025-01-01"]
    model = make_pipeline(**best_config)
    model.fit(training_and_validation[FEATURE_COLUMNS], training_and_validation[TARGET])
    test_prediction = model.predict(x_test)
    persistence_prediction = test["temperature_2m_max"].to_numpy()
    mean_baseline_prediction = np.full(len(test), training_and_validation[TARGET].mean())

    metrics = {
        "model": "RandomForestRegressor",
        "scikit_learn_version": sklearn.__version__,
        "target": "Next-day maximum temperature (°C)",
        "test": {
            "start": test["target_date"].min().strftime("%Y-%m-%d"),
            "end": test["target_date"].max().strftime("%Y-%m-%d"),
            "samples": int(len(test)),
            "mae_c": float(mean_absolute_error(y_test, test_prediction)),
            "rmse_c": float(np.sqrt(mean_squared_error(y_test, test_prediction))),
            "r2": float(r2_score(y_test, test_prediction)),
            "persistence_mae_c": float(mean_absolute_error(y_test, persistence_prediction)),
            "mean_baseline_mae_c": float(mean_absolute_error(y_test, mean_baseline_prediction)),
        },
        "validation": {"samples": int(len(validation)), "best_mae_c": best_validation_mae},
        "splits": {"train_samples": int(len(train)), "validation_samples": int(len(validation)), "test_samples": int(len(test))},
        "dataset": summary,
        "best_hyperparameters": best_config,
        "tuning_candidates": tuning_results,
        "feature_columns": FEATURE_COLUMNS,
        "trained_cities": sorted(data["city"].unique().tolist()),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    feature_names = model.named_steps["preprocess"].get_feature_names_out()
    importances = model.named_steps["model"].feature_importances_
    importance = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values("importance", ascending=False)
    importance.to_csv(REPORTS_DIR / "weather_feature_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    top = importance.head(12).sort_values("importance")
    ax.barh(top["feature"], top["importance"], color="#1683c4")
    ax.set(title="Top 12 đặc trưng của Random Forest", xlabel="Mức độ quan trọng")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "weather_feature_importance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, test_prediction, s=9, alpha=.22, color="#1683c4")
    low = min(float(y_test.min()), float(test_prediction.min()))
    high = max(float(y_test.max()), float(test_prediction.max()))
    ax.plot([low, high], [low, high], color="#e58b21", linestyle="--", label="Dự đoán hoàn hảo")
    ax.set(xlabel="Thực tế (°C)", ylabel="Mô hình (°C)", title="Thực tế và dự đoán trên tập test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "weather_test_predictions.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"\nTest model MAE:       {metrics['test']['mae_c']:.3f}°C")
    print(f"Test persistence MAE: {metrics['test']['persistence_mae_c']:.3f}°C")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()
