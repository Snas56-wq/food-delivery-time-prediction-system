"""Train, evaluate and save three regression models for delivery-time prediction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.pipeline_utils import load_and_prepare_data, make_preprocessor, readable_feature_name

ROOT = Path(__file__).resolve().parent


def build_models() -> dict:
    """Return the three algorithms requested in the project proposal."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regression": DecisionTreeRegressor(
            max_depth=14, min_samples_leaf=8, random_state=42
        ),
        "Random Forest Regression": RandomForestRegressor(
            n_estimators=120, max_depth=20, min_samples_leaf=3,
            random_state=42, n_jobs=-1
        ),
    }


def save_eda_outputs(df: pd.DataFrame, y: pd.Series, output_dir: Path) -> None:
    """Save reproducible EDA charts using the cleaned modelling dataset."""
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.hist(y, bins=30, edgecolor="black")
    plt.title("Distribution of Food Delivery Time")
    plt.xlabel("Delivery time (minutes)")
    plt.ylabel("Number of orders")
    plt.tight_layout()
    plt.savefig(output_dir / "delivery_time_distribution.png", dpi=160)
    plt.close()

    if "Road_traffic_density" in df.columns:
        order = [v for v in ["Low", "Medium", "High", "Jam"] if v in df["Road_traffic_density"].dropna().unique()]
        plt.figure(figsize=(8, 5))
        groups = [df.loc[df["Road_traffic_density"] == label, y.name].dropna().to_numpy() for label in order]
        if groups:
            plt.boxplot(groups, labels=order)
            plt.title("Delivery Time by Road Traffic Density")
            plt.xlabel("Road traffic density")
            plt.ylabel("Delivery time (minutes)")
            plt.tight_layout()
            plt.savefig(output_dir / "delivery_time_by_traffic.png", dpi=160)
            plt.close()

    numeric_df = df.select_dtypes(include=np.number)
    if not numeric_df.empty:
        plt.figure(figsize=(10, 7))
        corr = numeric_df.corr(numeric_only=True)
        figure, axis = plt.subplots(figsize=(10, 7))
        image = axis.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
        axis.set_xticks(range(len(corr.columns)), labels=corr.columns, rotation=75, ha="right")
        axis.set_yticks(range(len(corr.index)), labels=corr.index)
        axis.set_title("Correlation Heatmap – Numeric Variables")
        figure.colorbar(image, ax=axis, label="Correlation")
        figure.tight_layout()
        figure.savefig(output_dir / "correlation_heatmap.png", dpi=160)
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the food delivery time regression models.")
    parser.add_argument("--data", default=str(ROOT / "data" / "zomato_cleaned.csv"), help="Path to the dataset CSV")
    parser.add_argument("--test-size", type=float, default=0.20, help="Fraction reserved for testing (default: 0.20)")
    args = parser.parse_args()
    if not 0.1 <= args.test_size <= 0.4:
        raise SystemExit("--test-size must be between 0.10 and 0.40.")

    model_dir = ROOT / "models"
    output_dir = ROOT / "outputs"
    model_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)

    print("\nSMART FOOD DELIVERY TIME PREDICTION\n" + "=" * 44)
    df, X, y, numeric_features, categorical_features, target_col, cleaning = load_and_prepare_data(args.data)
    print(f"Rows read: {cleaning['original_rows']:,}")
    print(f"Rows used after target cleaning: {len(df):,}")
    print(f"Target: {target_col}")
    print(f"Features: {', '.join(X.columns)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42
    )
    metrics_rows = []
    fitted_models = {}
    test_predictions = pd.DataFrame({"Actual_Delivery_Time_min": y_test.to_numpy()})

    for name, estimator in build_models().items():
        pipeline = Pipeline([
            ("preprocessor", make_preprocessor(numeric_features, categorical_features)),
            ("model", estimator),
        ])
        print(f"\nTraining {name}...")
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        metrics_rows.append({
            "Model": name,
            "MAE_min": float(mean_absolute_error(y_test, predictions)),
            "RMSE_min": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "R2_Score": float(r2_score(y_test, predictions)),
        })
        fitted_models[name] = pipeline
        test_predictions[name.replace(" ", "_") + "_Prediction"] = predictions

    metrics = pd.DataFrame(metrics_rows).sort_values("MAE_min").reset_index(drop=True)
    metrics.to_csv(output_dir / "model_comparison.csv", index=False)
    test_predictions.to_csv(output_dir / "test_predictions.csv", index=False)

    best_name = str(metrics.loc[0, "Model"])
    best_model = fitted_models[best_name]
    joblib.dump(best_model, model_dir / "best_delivery_model.joblib")

    numeric_summary = {}
    for column in numeric_features:
        values = pd.to_numeric(X[column], errors="coerce").dropna()
        if not values.empty:
            numeric_summary[column] = {
                "min": float(values.min()),
                "max": float(values.max()),
                "median": float(values.median()),
            }
    categorical_options = {}
    for column in categorical_features:
        values = X[column].dropna().astype(str).str.strip()
        categorical_options[column] = sorted(values[values.ne("")].unique().tolist())

    metadata = {
        "best_model": best_name,
        "target_column": target_col,
        "feature_columns": list(X.columns),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "numeric_summary": numeric_summary,
        "categorical_options": categorical_options,
        "metrics": metrics.to_dict(orient="records"),
        "test_rows": int(len(X_test)),
        "dataset_rows_used": int(len(df)),
        "test_size": args.test_size,
        "random_state": 42,
    }
    (model_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    save_eda_outputs(df.assign(**{target_col: y}), y, output_dir)

    best_predictions = best_model.predict(X_test)
    low = float(min(y_test.min(), np.min(best_predictions)))
    high = float(max(y_test.max(), np.max(best_predictions)))
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, best_predictions, alpha=0.45)
    plt.plot([low, high], [low, high], linestyle="--", color="black")
    plt.title(f"Actual vs Predicted Delivery Time\n{best_name}")
    plt.xlabel("Actual delivery time (minutes)")
    plt.ylabel("Predicted delivery time (minutes)")
    plt.tight_layout()
    plt.savefig(output_dir / "actual_vs_predicted.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    chart_data = metrics.sort_values("MAE_min", ascending=False)
    plt.barh(chart_data["Model"], chart_data["MAE_min"])
    plt.title("Model Comparison – Mean Absolute Error")
    plt.xlabel("MAE (minutes; lower is better)")
    plt.ylabel("Regression model")
    plt.tight_layout()
    plt.savefig(output_dir / "model_comparison.png", dpi=160)
    plt.close()

    estimator = best_model.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        names = best_model.named_steps["preprocessor"].get_feature_names_out()
        importance = pd.Series(estimator.feature_importances_, index=names)
        importance = importance.sort_values(ascending=False).head(15).sort_values()
        plt.figure(figsize=(9, 6))
        importance.index = [readable_feature_name(name) for name in importance.index]
        plt.barh(importance.index, importance.values)
        plt.title("Top 15 Feature Importances – Selected Tree Model")
        plt.xlabel("Importance score")
        plt.tight_layout()
        plt.savefig(output_dir / "feature_importance.png", dpi=160)
        plt.close()

    print("\nMODEL COMPARISON (best model selected by lowest MAE)")
    print(metrics.to_string(index=False, formatters={
        "MAE_min": "{:.2f}".format,
        "RMSE_min": "{:.2f}".format,
        "R2_Score": "{:.3f}".format,
    }))
    print(f"\nSelected model: {best_name}")
    print("Saved trained model and metadata in models/.")
    print("Saved metrics, predictions and EDA charts in outputs/.")
    print("Optional local demo: streamlit run app.py")


if __name__ == "__main__":
    main()
