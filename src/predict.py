from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def predict_rop(inputs):
    """Predict ROP from one dictionary of drilling measurements."""
    root = Path(__file__).resolve().parents[1]
    package = joblib.load(
        root / "models" / "rop_random_forest.joblib"
    )

    model = package["model"]
    features = package["features"]

    # Check that the model and its saved input list agree.
    if list(model.feature_names_in_) != features:
        raise ValueError("Model feature metadata does not match.")

    if not isinstance(inputs, dict):
        raise ValueError("Inputs must be a dictionary.")

    missing = set(features) - set(inputs)
    extra = set(inputs) - set(features)

    if missing or extra:
        raise ValueError(
            f"Missing inputs: {sorted(missing)}; "
            f"unexpected inputs: {sorted(extra)}"
        )

    # Reject text, missing values, infinity, and true/false values.
    values = []
    for feature in features:
        value = inputs[feature]
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"{feature} must be a number.")

        if not np.isfinite(value):
            raise ValueError(f"{feature} must be finite.")

        values.append(float(value))

    # Use the exact column order expected by the trained model.
    frame = pd.DataFrame([values], columns=features)
    prediction = float(model.predict(frame)[0])

    if not np.isfinite(prediction):
        raise ValueError("The model returned a non-finite prediction.")

    return {
        "predicted_rop_m_per_h": prediction,
        "model_version": package["model_version"],
    }