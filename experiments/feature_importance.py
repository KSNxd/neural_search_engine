
import joblib
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

artifact = joblib.load(
    ROOT / "models/ltr_ranker.joblib"
)

ranker = artifact["model"]
feature_names = artifact["feature_names"]

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": ranker.feature_importances_
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========\n")

print(importance.to_string(index=False))

print("\nFeature importance type: Split count")
