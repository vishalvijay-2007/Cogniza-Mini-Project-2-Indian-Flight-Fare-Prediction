
from __future__ import annotations
import re
import numpy as np
import pandas as pd

def load_flight_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    # Normalize common target names.
    rename = {}
    for col in df.columns:
        key = col.strip().lower().replace(" ", "_")
        if key in {"price", "fare", "ticket_price", "flight_price"}:
            rename[col] = "Price"
    df = df.rename(columns=rename)
    if "Price" not in df.columns:
        raise ValueError(
            "Could not find fare target column. Expected a column named Price or Fare. "
            f"Available columns: {list(df.columns)}"
        )
    df["Price"] = pd.to_numeric(df["Price"].astype(str).str.replace(",", "", regex=False), errors="coerce")
    df = df.dropna(subset=["Price"]).copy()
    return df

def _duration_to_minutes(value):
    if pd.isna(value):
        return np.nan
    s = str(value).strip().lower()
    # Formats such as '2h 50m', '5h', '45m', or '2:50'
    if ":" in s and not re.search(r"[hm]", s):
        parts = s.split(":")
        try:
            return int(parts[0]) * 60 + int(parts[1])
        except Exception:
            return np.nan
    hours = re.search(r"(\d+(?:\.\d+)?)\s*h", s)
    mins = re.search(r"(\d+(?:\.\d+)?)\s*m", s)
    total = (float(hours.group(1)) * 60 if hours else 0) + (float(mins.group(1)) if mins else 0)
    return total if hours or mins else np.nan

def prepare_features(data: pd.DataFrame, training: bool = True):
    df = data.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # Remove common index columns.
    df = df.loc[:, ~df.columns.str.lower().str.startswith("unnamed")]

    # Parse journey date into useful calendar features.
    if "Date_of_Journey" in df.columns:
        dates = pd.to_datetime(df["Date_of_Journey"], dayfirst=True, errors="coerce")
        df["Journey_Month"] = dates.dt.month
        df["Journey_Day"] = dates.dt.day
        df = df.drop(columns=["Date_of_Journey"])

    # Extract hour/minute from departure and arrival.
    for col, prefix in [("Dep_Time", "Dep"), ("Arrival_Time", "Arrival")]:
        if col in df.columns:
            parsed = pd.to_datetime(df[col].astype(str).str.split().str[0], format="%H:%M", errors="coerce")
            df[f"{prefix}_Hour"] = parsed.dt.hour
            df[f"{prefix}_Minute"] = parsed.dt.minute
            df = df.drop(columns=[col])

    if "Duration" in df.columns:
        df["Duration_Minutes"] = df["Duration"].apply(_duration_to_minutes)
        df = df.drop(columns=["Duration"])

    if "Total_Stops" in df.columns:
        stop_text = df["Total_Stops"].astype(str).str.lower().str.strip()
        stop_map = {"non-stop": 0, "non stop": 0, "zero": 0, "1 stop": 1, "2 stops": 2, "3 stops": 3, "4 stops": 4}
        extracted = stop_text.map(stop_map)
        extracted = extracted.fillna(pd.to_numeric(stop_text.str.extract(r"(\d+)")[0], errors="coerce"))
        df["Total_Stops"] = extracted

    # Drop highly specific route text if Source and Destination are already present.
    if "Route" in df.columns and {"Source", "Destination"}.issubset(df.columns):
        df = df.drop(columns=["Route"])

    if training and "Price" in df.columns:
        y = pd.to_numeric(df.pop("Price"), errors="coerce")
    else:
        y = None

    # Avoid raw text fields that are mostly free-form and may leak identifiers.
    return df, y

def clean_feature_frame(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = X[col].replace({"nan": np.nan, "None": np.nan, "": np.nan})
    return X
