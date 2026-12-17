
from pathlib import Path
import sys
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flight_fare_utils import prepare_features, clean_feature_frame

model_path = ROOT / "models" / "flight_fare_model.joblib"
if not model_path.exists():
    raise FileNotFoundError("Model not found. Run: python src/train_model.py")

# Example row based on the common Indian flight fare dataset.
# Change values/columns to match the dataset used for training.
sample = pd.DataFrame([{
    "Airline": "IndiGo",
    "Source": "Delhi",
    "Destination": "Cochin",
    "Total_Stops": "1 stop",
    "Date_of_Journey": "24/03/2019",
    "Dep_Time": "10:00",
    "Arrival_Time": "13:00",
    "Duration": "3h 0m",
    "Additional_Info": "No info"
}])

X, _ = prepare_features(sample, training=False)
X = clean_feature_frame(X)
model = joblib.load(model_path)
print("Estimated flight fare:", round(float(model.predict(X)[0]), 2))
