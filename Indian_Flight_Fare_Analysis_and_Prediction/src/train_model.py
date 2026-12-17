
from pathlib import Path
import argparse, json, sys
import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flight_fare_utils import load_flight_data, prepare_features, clean_feature_frame

def main():
    parser = argparse.ArgumentParser(description="Train an Indian flight fare prediction model.")
    parser.add_argument("--data", default=str(ROOT / "data" / "flight_price.csv"))
    parser.add_argument("--model-out", default=str(ROOT / "models" / "flight_fare_model.joblib"))
    parser.add_argument("--metrics-out", default=str(ROOT / "reports" / "model_metrics.json"))
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}\nPut the CSV in data/flight_price.csv.")
    raw = load_flight_data(data_path)
    X, y = prepare_features(raw, training=True)
    valid = y.notna()
    X, y = clean_feature_frame(X.loc[valid]), y.loc[valid]
    if len(X) < 20:
        raise ValueError("At least 20 valid rows are recommended for a train/test split.")

    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers = []
    if numeric:
        numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
        transformers.append(("num", numeric_pipe, numeric))
    if categorical:
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(("cat", categorical_pipe, categorical))
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    model = RandomForestRegressor(n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=-1)
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    metrics = {
        "model": "RandomForestRegressor",
        "rows_used": int(len(X)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "MAE": float(mean_absolute_error(y_test, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        "R2": float(r2_score(y_test, pred))
    }
    model_out, metrics_out = Path(args.model_out), Path(args.metrics_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_out)
    metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved model: {model_out}")
    print(f"Saved metrics: {metrics_out}")

if __name__ == "__main__":
    main()
