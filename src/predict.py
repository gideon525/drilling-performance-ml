import json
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

    # Load limits calculated from training wells only.
    limits = json.loads(
        (root / "models" / "rop_input_ranges.json").read_text(
            encoding="utf-8"
        )
    )

    if limits["model_version"] != package["model_version"]:
        raise ValueError("Input ranges belong to a different model version.")

    if limits["training_wells"] != package["training_wells"]:
        raise ValueError("Input ranges use different training wells.")

    if set(limits["ranges"]) != set(features):
        raise ValueError("Input ranges do not match the model features.")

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

    values = []
    for feature in features:
        value = inputs[feature]

        # Reject text, true/false, missing values, and infinity.
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"{feature} must be a number.")

        if not np.isfinite(value):
            raise ValueError(f"{feature} must be finite.")

        lower = limits["ranges"][feature]["min"]
        upper = limits["ranges"][feature]["max"]

        if not lower <= value <= upper:
            raise ValueError(
                f"{feature} is outside the training range "
                f"[{lower}, {upper}]. Received: {value}"
            )

        values.append(float(value))

    # Preserve the input names and order used during training.
    frame = pd.DataFrame([values], columns=features)
    prediction = float(model.predict(frame)[0])

    if not np.isfinite(prediction):
        raise ValueError("The model returned a non-finite prediction.")

    return {
        "predicted_rop_m_per_h": prediction,
        "model_version": package["model_version"],
    }