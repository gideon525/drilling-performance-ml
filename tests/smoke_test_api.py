import json
import math
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def main():
    root = Path(__file__).resolve().parents[1]
    limits = json.loads(
        (root / "models" / "rop_input_ranges.json").read_text(
            encoding="utf-8"
        )
    )

    # Synthetic inputs check the software, not model accuracy.
    inputs = {
        name: (bounds["min"] + bounds["max"]) / 2
        for name, bounds in limits["ranges"].items()
    }

    request = Request(
        "http://127.0.0.1:8000/predict",
        data=json.dumps({"inputs": inputs}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request, timeout=30) as response:
        if response.status != 200:
            raise RuntimeError("Expected HTTP 200.")
        result = json.load(response)

    prediction = result["predicted_rop_m_per_h"]
    if isinstance(prediction, bool) or not isinstance(
        prediction, (int, float)
    ):
        raise RuntimeError("Prediction must be numeric.")
    if not math.isfinite(prediction):
        raise RuntimeError("Prediction must be finite.")
    if result["model_version"] != limits["model_version"]:
        raise RuntimeError("Unexpected model version.")

    print("PASS: Container API returned a finite ROP prediction.")

    invalid_request = Request(
        "http://127.0.0.1:8000/predict",
        data=json.dumps({"inputs": {}}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(invalid_request, timeout=30):
            raise RuntimeError("Incomplete inputs were accepted.")
    except HTTPError as error:
        if error.code != 422:
            raise
        print("PASS: Container API rejected incomplete inputs.")


if __name__ == "__main__":
    main()
