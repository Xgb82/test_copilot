from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = PROJECT_ROOT / "data" / "data_sales_practice.xlsx"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def identify_column_types(frame):
    numerical = []
    categorical = []
    dates = []

    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_bool_dtype(series):
            categorical.append(column)
        elif pd.api.types.is_datetime64_any_dtype(series):
            dates.append(column)
        elif pd.api.types.is_numeric_dtype(series):
            numerical.append(column)
        else:
            non_missing = series.dropna()
            name_suggests_date = any(
                token in str(column).lower() for token in ("date", "time")
            )
            if name_suggests_date and not non_missing.empty:
                parsed = pd.to_datetime(non_missing, errors="coerce")
                if parsed.notna().mean() >= 0.8:
                    dates.append(column)
                    continue
            categorical.append(column)

    return numerical, categorical, dates


def report_sheet(name, frame):
    print(f"\n{'=' * 78}\nWorksheet: {name} | rows: {len(frame)} | columns: {len(frame.columns)}")
    numerical, categorical, dates = identify_column_types(frame)
    print(f"Numerical columns ({len(numerical)}): {numerical}")
    print(f"Categorical columns ({len(categorical)}): {categorical}")
    print(f"Date columns ({len(dates)}): {dates}")

    missing = frame.isna().sum()
    missing = missing[missing > 0]
    print(f"Missing values by column: {missing.to_dict() if not missing.empty else 'none'}")
    print(f"Exact duplicate rows: {int(frame.duplicated().sum())}")

    id_columns = [
        column
        for column in frame.columns
        if "id" in str(column).lower()
    ]
    for column in id_columns:
        duplicate_ids = int(frame[column].duplicated(keep=False).sum())
        print(f"Rows with repeated values in identifier-like column {column!r}: {duplicate_ids}")

    if numerical:
        print("Numerical descriptive statistics:")
        print(frame[numerical].describe().to_string())
        for column in numerical:
            values = frame[column].dropna()
            if not values.empty and (values < 0).any():
                print(f"Potential quality issue: {column!r} contains negative values.")

    if categorical:
        print("Categorical distinct counts:")
        print(frame[categorical].nunique(dropna=True).to_string())
        for column in categorical:
            values = frame[column].dropna()
            if values.map(lambda value: isinstance(value, str) and not value.strip()).any():
                print(f"Potential quality issue: {column!r} contains blank text values.")

    for column in dates:
        parsed = pd.to_datetime(frame[column], errors="coerce")
        invalid = int((frame[column].notna() & parsed.isna()).sum())
        if parsed.notna().any():
            print(
                f"Date range for {column!r}: {parsed.min()} to {parsed.max()}"
            )
        if invalid:
            print(f"Potential quality issue: {column!r} has {invalid} unparseable dates.")

    if "delivery_days" in frame.columns:
        zero_delivery = frame["delivery_days"].eq(0)
        if zero_delivery.any():
            if "sales_channel" in frame.columns:
                counts = (
                    frame.loc[zero_delivery, "sales_channel"]
                    .value_counts(dropna=False)
                    .to_dict()
                )
                print(
                    "Review zero delivery-day records by sales channel "
                    f"(may reflect in-store fulfillment): {counts}"
                )
            else:
                print(
                    "Review zero delivery-day records; they may reflect "
                    "same-day or non-delivery fulfillment."
                )

    return numerical, categorical, dates


def save_sales_charts(frame):
    required = {
        "order_date",
        "units",
        "unit_price_eur",
        "discount_pct",
        "category",
        "delivery_days",
        "sales_channel",
    }
    missing_columns = required.difference(frame.columns)
    if missing_columns:
        print(
            "\nSales visualizations skipped; required existing columns are missing: "
            f"{sorted(missing_columns)}"
        )
        return []

    data = frame.copy()
    data["order_date"] = pd.to_datetime(data["order_date"], errors="coerce")
    data["net_sales_eur"] = (
        data["units"] * data["unit_price_eur"] * (1 - data["discount_pct"])
    )
    data = data.dropna(subset=["order_date", "net_sales_eur"])
    generated = []
    sns.set_theme(style="whitegrid")

    monthly = (
        data.assign(month=data["order_date"].dt.to_period("M").dt.to_timestamp())
        .groupby("month", as_index=False)["net_sales_eur"]
        .sum()
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=monthly, x="month", y="net_sales_eur", marker="o", ax=ax)
    ax.set(title="Monthly net sales before return adjustment", xlabel="Month", ylabel="EUR")
    fig.autofmt_xdate()
    fig.tight_layout()
    path = OUTPUT_DIR / "monthly_net_sales.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    generated.append(path)

    category_sales = (
        data.groupby("category", as_index=False)["net_sales_eur"]
        .sum()
        .sort_values("net_sales_eur", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=category_sales, x="category", y="net_sales_eur", ax=ax)
    ax.set(title="Net sales before return adjustment by category", xlabel="Category", ylabel="EUR")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    path = OUTPUT_DIR / "net_sales_by_category.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    generated.append(path)

    delivery = data.dropna(subset=["delivery_days", "sales_channel"])
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=delivery, x="sales_channel", y="delivery_days", ax=ax)
    ax.set(title="Delivery-time distribution by sales channel", xlabel="Sales channel", ylabel="Delivery days")
    fig.tight_layout()
    path = OUTPUT_DIR / "delivery_days_by_channel.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    generated.append(path)
    return generated


def print_sales_summary(frame):
    required = {"order_date", "units", "unit_price_eur", "discount_pct", "category"}
    if not required.issubset(frame.columns):
        print("\nMain sales findings unavailable because required columns were not present.")
        return

    data = frame.copy()
    data["order_date"] = pd.to_datetime(data["order_date"], errors="coerce")
    data["net_sales_eur"] = (
        data["units"] * data["unit_price_eur"] * (1 - data["discount_pct"])
    )
    data = data.dropna(subset=["order_date", "net_sales_eur"])
    if data.empty:
        print("\nMain sales findings unavailable: no valid dated sales records.")
        return

    category_totals = data.groupby("category")["net_sales_eur"].sum().sort_values(ascending=False)
    print("\nMain analytical findings:")
    print(
        f"- {len(data)} usable sales rows span "
        f"{data['order_date'].min().date()} through {data['order_date'].max().date()}."
    )
    print(
        f"- Calculated net sales before return adjustment total "
        f"EUR {data['net_sales_eur'].sum():,.2f} "
        "(units * unit price * (1 - discount))."
    )
    if not category_totals.empty:
        print(
            f"- Highest-sales category: {category_totals.index[0]} "
            f"(EUR {category_totals.iloc[0]:,.2f})."
        )
    if "returned" in frame.columns:
        returns = frame["returned"].astype("string").str.strip().str.casefold()
        valid_returns = returns.isin(["yes", "no"])
        if valid_returns.any():
            return_rate = returns[valid_returns].eq("yes").mean() * 100
            print(
                f"- Return status is 'Yes' for {return_rate:.1f}% of "
                f"{int(valid_returns.sum())} rows with recognized Yes/No status; "
                "revenue is not adjusted for returns."
            )
    if "customer_rating" in frame.columns:
        ratings = frame["customer_rating"]
        print(
            f"- Customer ratings are missing for {int(ratings.isna().sum())} "
            f"of {len(frame)} rows ({ratings.isna().mean():.1%}); "
            f"observed mean: {ratings.mean():.2f}."
        )


def main():
    if not WORKBOOK.is_file():
        raise FileNotFoundError(f"Workbook not found: {WORKBOOK}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    workbook = pd.ExcelFile(WORKBOOK)
    worksheets = {}
    print(f"Workbook: {WORKBOOK.name}")
    for sheet_name in workbook.sheet_names:
        frame = pd.read_excel(workbook, sheet_name=sheet_name)
        worksheets[sheet_name] = frame
        report_sheet(sheet_name, frame)

    if "Sales_Data" in worksheets:
        charts = save_sales_charts(worksheets["Sales_Data"])
        print("\nSaved visualizations:")
        for chart in charts:
            print(f"- {chart.name}")
        print_sales_summary(worksheets["Sales_Data"])
    else:
        print("\nNo worksheet named 'Sales_Data'; sales-specific charts and summary were skipped.")

    print(
        "\nFurther investigations: compare sales and return rates by region/channel over time; "
        "check whether missing ratings are concentrated in particular groups; and confirm "
        "whether returned orders should be excluded from a realized-revenue metric."
    )


if __name__ == "__main__":
    main()
