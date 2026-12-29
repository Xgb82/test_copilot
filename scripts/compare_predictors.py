from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from boruta import BorutaPy
from matplotlib.patches import Patch
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = PROJECT_ROOT / "data" / "data_sales_practice.xlsx"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
TARGET = "unit_price_eur"
NUMERIC_FEATURES = [
    "units",
    "discount_pct",
    "shipping_cost_eur",
    "delivery_days",
    "customer_rating",
]
CATEGORICAL_FEATURES = [
    "region",
    "sales_channel",
    "category",
    "product",
    "returned",
    "order_month",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_data():
    frame = pd.read_excel(WORKBOOK, sheet_name="Sales_Data")
    required = {
        TARGET,
        "order_date",
        "region",
        "sales_channel",
        "category",
        "product",
        "returned",
        *NUMERIC_FEATURES,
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
    return frame[FEATURES], frame[TARGET]


def make_preprocessor(features):
    numeric = [feature for feature in features if feature in NUMERIC_FEATURES]
    categorical = [feature for feature in features if feature in CATEGORICAL_FEATURES]
    transformers = []

    if numeric:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            )
        )

    return ColumnTransformer(transformers, remainder="drop")


def cv_rmse(features, X, y, splits):
    scores = []
    for train_index, test_index in splits:
        model = Pipeline(
            [
                ("preprocessor", make_preprocessor(features)),
                ("regression", LinearRegression()),
            ]
        )
        model.fit(X.iloc[train_index][features], y.iloc[train_index])
        predictions = model.predict(X.iloc[test_index][features])
        scores.append(
            float(np.sqrt(mean_squared_error(y.iloc[test_index], predictions)))
        )
    return np.asarray(scores)


def boruta_screen(X, y):
    preprocessor = make_preprocessor(FEATURES)
    transformed = preprocessor.fit_transform(X[FEATURES])
    if sparse.issparse(transformed):
        transformed = transformed.toarray()
    encoded_names = preprocessor.get_feature_names_out()
    forest = RandomForestRegressor(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=2026,
        n_jobs=-1,
    )
    selector = BorutaPy(
        estimator=forest,
        n_estimators="auto",
        max_iter=100,
        random_state=2026,
        verbose=0,
    )
    selector.fit(transformed, y.to_numpy())

    rows = []
    for name, confirmed, tentative, rank in zip(
        encoded_names,
        selector.support_,
        selector.support_weak_,
        selector.ranking_,
    ):
        encoded_name = name.split("__", 1)[-1]
        source = next(
            (
                feature
                for feature in FEATURES
                if encoded_name == feature or encoded_name.startswith(feature + "_")
            ),
            encoded_name,
        )
        rows.append(
            {
                "variable": source,
                "encoded_feature": name,
                "status": "confirmed"
                if confirmed
                else "tentative"
                if tentative
                else "rejected",
                "rank": int(rank),
                "mean_rf_importance": float(
                    np.nanmean(selector.importance_history_[1:, len(rows)])
                ),
            }
        )
    return pd.DataFrame(rows)


def save_boruta_chart(summary):
    plotted = summary.sort_values("mean_rf_importance", ascending=True)
    colors = [
        "tab:green" if count > 0 else "tab:gray"
        for count in plotted["confirmed_features"]
    ]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(plotted.index, plotted["mean_rf_importance"], color=colors)
    ax.set(
        title="Boruta random-forest importance by predictor",
        xlabel="Mean impurity importance (summed across encoded levels)",
        ylabel="Predictor",
    )
    ax.grid(axis="x", alpha=0.25)
    ax.legend(
        handles=[
            Patch(facecolor="tab:green", label="Boruta confirmed"),
            Patch(facecolor="tab:gray", label="Not confirmed"),
        ]
    )
    fig.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / "boruta_feature_importance.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"\nSaved Boruta feature-importance chart: {output.name}")


def main():
    if not WORKBOOK.is_file():
        raise FileNotFoundError(f"Workbook not found: {WORKBOOK}")

    X, y = load_data()
    splitter = RepeatedKFold(n_splits=5, n_repeats=5, random_state=2026)
    splits = list(splitter.split(X, y))

    baseline = []
    for train_index, test_index in splits:
        baseline_prediction = np.full(
            len(test_index), y.iloc[train_index].mean(), dtype=float
        )
        baseline.append(
            float(
                np.sqrt(
                    mean_squared_error(y.iloc[test_index], baseline_prediction)
                )
            )
        )

    full_scores = cv_rmse(FEATURES, X, y, splits)
    print(f"Usable rows: {len(y)}")
    print(
        f"Baseline mean-prediction CV RMSE: {np.mean(baseline):.3f} EUR "
        f"(SD across folds: {np.std(baseline, ddof=1):.3f})"
    )
    print(
        f"Full linear-regression CV RMSE: {np.mean(full_scores):.3f} EUR "
        f"(SD across folds: {np.std(full_scores, ddof=1):.3f})"
    )
    print("\nLinear-model feature comparison (same repeated CV folds):")
    print(
        "Variable | Single-variable RMSE | RMSE without variable | "
        "Drop-column delta vs full"
    )

    comparisons = []
    full_mean = float(np.mean(full_scores))
    for feature in FEATURES:
        single_scores = cv_rmse([feature], X, y, splits)
        reduced_features = [name for name in FEATURES if name != feature]
        reduced_scores = cv_rmse(reduced_features, X, y, splits)
        single_mean = float(np.mean(single_scores))
        reduced_mean = float(np.mean(reduced_scores))
        delta = reduced_mean - full_mean
        comparisons.append(
            {
                "variable": feature,
                "single_rmse_eur": single_mean,
                "drop_rmse_eur": reduced_mean,
                "drop_delta_eur": delta,
            }
        )

    comparisons.sort(key=lambda result: result["drop_delta_eur"], reverse=True)
    for result in comparisons:
        print(
            f"{result['variable']} | {result['single_rmse_eur']:.3f} | "
            f"{result['drop_rmse_eur']:.3f} | {result['drop_delta_eur']:+.3f}"
        )

    print("\nBoruta screening (one-hot encoded fields, full dataset):")
    boruta = boruta_screen(X, y)
    summary = (
        boruta.assign(
            confirmed=boruta["status"].eq("confirmed"),
            tentative=boruta["status"].eq("tentative"),
        )
        .groupby("variable", sort=False)
        .agg(
            confirmed_features=("confirmed", "sum"),
            tentative_features=("tentative", "sum"),
            encoded_features=("status", "size"),
            mean_rf_importance=("mean_rf_importance", "sum"),
        )
        .reindex(FEATURES)
        .fillna(0)
    )
    print(summary.to_string())
    save_boruta_chart(summary)
    confirmed_variables = summary.index[summary["confirmed_features"] > 0].tolist()
    tentative_variables = summary.index[
        (summary["confirmed_features"] == 0) & (summary["tentative_features"] > 0)
    ].tolist()
    print(f"Variables with confirmed Boruta features: {confirmed_variables}")
    print(f"Variables with only tentative Boruta features: {tentative_variables}")
    print(
        "\nInterpretation: positive drop-column delta means removing a variable "
        "worsened cross-validated RMSE. Boruta is a separate random-forest "
        "screening result on all rows, not a cross-validated performance estimate. "
        "Categorical variables are represented by one-hot columns, then summarized "
        "back to their source variable."
    )


if __name__ == "__main__":
    main()
