"""
Crop type classification using a Random Forest on per-pixel/per-field
spectral + textural features derived from Sentinel-2 + Sentinel-1.

For a hackathon MVP this trains on labeled training polygons (you'll
need a small labeled dataset -- even 20-30 hand-labeled field polygons
per crop type is enough to get a working demo). If you don't have
ground truth, start with the synthetic sample below to validate the
pipeline runs end-to-end, then swap in real labels.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib


FEATURE_COLUMNS = [
    "ndvi", "ndmi", "vv", "vh", "vh_vv_ratio",
    "ndvi_std", "b2", "b3", "b4", "b8", "b11",
]

CROP_LABELS = ["rice", "wheat", "maize", "cotton", "sugarcane",
               "soybean", "groundnut", "vegetables", "fallow", "other"]


def generate_synthetic_training_data(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Generates plausible synthetic feature distributions per crop type so
    the pipeline can be built/tested before real labeled data exists.
    Replace with real extracted features once you have labeled polygons.
    """
    rng = np.random.default_rng(seed)
    rows = []
    crop_profiles = {
        "rice":        dict(ndvi=0.75, ndmi=0.45, vh_vv=0.35),
        "wheat":       dict(ndvi=0.55, ndmi=0.20, vh_vv=0.20),
        "maize":       dict(ndvi=0.70, ndmi=0.30, vh_vv=0.25),
        "cotton":      dict(ndvi=0.60, ndmi=0.15, vh_vv=0.18),
        "sugarcane":   dict(ndvi=0.80, ndmi=0.35, vh_vv=0.30),
        "soybean":     dict(ndvi=0.65, ndmi=0.25, vh_vv=0.22),
        "groundnut":   dict(ndvi=0.50, ndmi=0.18, vh_vv=0.19),
        "vegetables":  dict(ndvi=0.58, ndmi=0.28, vh_vv=0.24),
        "fallow":      dict(ndvi=0.15, ndmi=0.05, vh_vv=0.12),
        "other":       dict(ndvi=0.35, ndmi=0.15, vh_vv=0.17),
    }

    for _ in range(n_samples):
        crop = rng.choice(CROP_LABELS)
        p = crop_profiles[crop]
        ndvi = np.clip(rng.normal(p["ndvi"], 0.08), -1, 1)
        ndmi = np.clip(rng.normal(p["ndmi"], 0.06), -1, 1)
        vv = rng.normal(-12, 2)
        vh = rng.normal(-18, 2)
        vh_vv_ratio = np.clip(rng.normal(p["vh_vv"], 0.04), 0, 1)
        rows.append({
            "ndvi": ndvi, "ndmi": ndmi, "vv": vv, "vh": vh,
            "vh_vv_ratio": vh_vv_ratio, "ndvi_std": abs(rng.normal(0.05, 0.02)),
            "b2": rng.normal(800, 100), "b3": rng.normal(1000, 120),
            "b4": rng.normal(900, 110), "b8": rng.normal(2800, 300),
            "b11": rng.normal(1800, 200), "crop_type": crop,
        })
    return pd.DataFrame(rows)


def train_classifier(df: pd.DataFrame):
    X = df[FEATURE_COLUMNS]
    y = df["crop_type"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=300, max_depth=15, min_samples_leaf=3,
        class_weight="balanced", random_state=42, n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}\n")
    print(classification_report(y_test, y_pred))

    importances = pd.Series(clf.feature_importances_, index=FEATURE_COLUMNS)
    print("\nTop feature importances:")
    print(importances.sort_values(ascending=False).head(6))

    return clf


if __name__ == "__main__":
    print("Generating synthetic training data (replace with real labeled "
          "field polygons once available)...")
    df = generate_synthetic_training_data()

    print("Training Random Forest crop classifier...")
    model = train_classifier(df)

    joblib.dump(model, "crop_classifier.joblib")
    print("\nModel saved to crop_classifier.joblib")
