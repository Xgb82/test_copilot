from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = PROJECT_ROOT / "data" / "data_sales_practice.xlsx"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"
TARGET = "unit_price_eur"
NUMERIC_FEATURES = ["units", "shipping_cost_eur"]
CATEGORICAL_FEATURES = [
    "region",
    "sales_channel",
    "category",
    "product",
    "order_month",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
RANDOM_STATE = 2026


def load_data():
    frame = pd.read_excel(WORKBOOK, sheet_name="Sales_Data")
    required = {
        TARGET,
        "order_date",
        *NUMERIC_FEATURES,
        "region",
        "sales_channel",
        "category",
        "product",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Required workbook columns are missing: {sorted(missing)}")

    frame["order_month"] = (
        pd.to_datetime(frame["order_date"], errors="coerce")
        .dt.month.astype("Int64")
        .astype("string")
    )
    frame = frame.dropna(subset=[TARGET, "order_month"]).reset_index(drop=True)
    X = frame[FEATURES]
    y = frame[TARGET]
    order_ids = pd.Series(
        frame["order_id"].to_numpy()
        if "order_id" in frame.columns
        else frame.index.to_numpy()
    )
    return X, y, order_ids


def make_preprocessor(scale):
    numeric_pipeline = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        numeric_pipeline.append(("scaler", StandardScaler()))

    numeric_transformer = Pipeline(numeric_pipeline)
    categorical_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            ("categorical", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    if scale:
        return Pipeline(
            [
                ("columns", preprocessor),
                ("feature_scaler", StandardScaler(with_mean=False)),
            ]
        )
    return preprocessor


def main():
    if not WORKBOOK.is_file():
        raise FileNotFoundError(f"Workbook not found: {WORKBOOK}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    X, y, order_ids = load_data()
    indices = np.arange(len(y))
    train_indices, test_indices = train_test_split(
        indices, test_size=0.20, random_state=RANDOM_STATE
    )
    X_train, X_test = X.iloc[train_indices], X.iloc[test_indices]
    y_train, y_test = y.iloc[train_indices], y.iloc[test_indices]
    cv = KFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)

    glm_pipeline = Pipeline(
        [
            ("preprocessor", make_preprocessor(scale=True)),
            (
                "model",
                ElasticNet(max_iter=100_000, tol=1e-4, random_state=RANDOM_STATE),
            ),
        ]
    )
    glm_search = GridSearchCV(
        glm_pipeline,
        param_grid={
            "model__alpha": np.logspace(-3, 2, 16),
            "model__l1_ratio": [0.1, 0.5, 0.9, 1.0],
        },
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )

    forest_pipeline = Pipeline(
        [
            ("preprocessor", make_preprocessor(scale=False)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=300,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    forest_search = GridSearchCV(
        forest_pipeline,
        param_grid={
            "model__max_features": [1.0, "sqrt"],
            "model__min_samples_leaf": [1, 2, 4],
        },
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=1,
        refit=True,
    )

    print(f"Rows: {len(y)} | training: {len(train_indices)} | test: {len(test_indices)}")
    print("Training-only tuning: 4-fold shuffled CV; test set is held out.")
    print(f"Predictors: {FEATURES}")
    print("Fitting GLMNet-style ElasticNet...")
    glm_search.fit(X_train, y_train)
    print("Fitting Random Forest...")
    forest_search.fit(X_train, y_train)

    predictions = {
        "glmnet_prediction_eur": glm_search.predict(X_test),
        "random_forest_prediction_eur": forest_search.predict(X_test),
    }
    predictions["mean_baseline_prediction_eur"] = np.full(
        len(y_test), y_train.mean(), dtype=float
    )
    test_metrics = {
        name: float(np.sqrt(mean_squared_error(y_test, prediction)))
        for name, prediction in predictions.items()
    }
    cv_rmse = {
        "GLMNet (ElasticNet)": -float(glm_search.best_score_),
        "Random Forest": -float(forest_search.best_score_),
    }

    print("\nBest training CV RMSE:")
    for name, score in cv_rmse.items():
        print(f"- {name}: EUR {score:.3f}")
    print("\nUntouched 20% test-set RMSE:")
    print(f"- GLMNet (ElasticNet): EUR {test_metrics['glmnet_prediction_eur']:.3f}")
    print(
        "- Random Forest: "
        f"EUR {test_metrics['random_forest_prediction_eur']:.3f}"
    )
    print(
        "- Mean-price baseline: "
        f"EUR {test_metrics['mean_baseline_prediction_eur']:.3f}"
    )
    print(f"\nBest ElasticNet parameters: {glm_search.best_params_}")
    print(f"Best Random Forest parameters: {forest_search.best_params_}")

    model_paths = {
        "GLMNet (ElasticNet)": MODELS_DIR / "glmnet_unit_price_model.joblib",
        "Random Forest": MODELS_DIR / "random_forest_unit_price_model.joblib",
    }
    joblib.dump(glm_search.best_estimator_, model_paths["GLMNet (ElasticNet)"])
    joblib.dump(forest_search.best_estimator_, model_paths["Random Forest"])
    print("\nSaved fitted model pipelines:")
    for model_name, model_path in model_paths.items():
        print(f"- {model_name}: {model_path.name}")

    test_results = pd.DataFrame(
        {
            "order_id": order_ids.iloc[test_indices].to_numpy(),
            "actual_unit_price_eur": y_test.to_numpy(),
            **predictions,
        }
    )
    predictions_path = OUTPUT_DIR / "unit_price_test_predictions.csv"
    test_results.to_csv(predictions_path, index=False)
    print(f"\nSaved all test actuals and predictions: {predictions_path.name}")
    print("\nFirst 12 test-set comparisons:")
    print(test_results.head(12).round(2).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(
        y_test,
        predictions["glmnet_prediction_eur"],
        alpha=0.65,
        label="GLMNet (ElasticNet)",
    )
    ax.scatter(
        y_test,
        predictions["random_forest_prediction_eur"],
        alpha=0.65,
        label="Random Forest",
    )
    limits = [
        min(float(y_test.min()), min(prediction.min() for prediction in predictions.values())),
        max(float(y_test.max()), max(prediction.max() for prediction in predictions.values())),
    ]
    ax.plot(limits, limits, linestyle="--", color="black", label="Perfect prediction")
    ax.set(
        title="Test-set actual vs. predicted unit price",
        xlabel="Actual unit price (EUR)",
        ylabel="Predicted unit price (EUR)",
    )
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    plot_path = OUTPUT_DIR / "unit_price_test_actual_vs_predicted.png"
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    print(f"Saved test comparison chart: {plot_path.name}")


if __name__ == "__main__":
    main()
