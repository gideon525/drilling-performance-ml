from hashlib import sha256
from pathlib import Path

import joblib
import mlflow


def main():
    # Find the project regardless of where the command is run.
    root = Path(__file__).resolve().parents[1]
    model_path = root / "models" / "rop_random_forest.joblib"
    report_path = root / "reports" / "model_evaluation_summary.md"

    for path in (model_path, report_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required file missing: {path}")

    # Identify the exact model associated with these historical scores.
    fingerprint = sha256(model_path.read_bytes()).hexdigest()
    expected = (
        "e5f48d5e56e0d1463dbbe8c1fab5afb4e"
        "75439bfffb5f3067403702d458eb4bb"
    )
    if fingerprint != expected:
        raise ValueError(
            "Model changed. Verify its evaluation before tracking these scores."
        )

    artifact = joblib.load(model_path)
    model = artifact["model"]

    database = (root / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{database}")
    mlflow.set_experiment("Drilling ROP")

    with mlflow.start_run(run_name="existing-model-v1-script") as run:
        mlflow.log_params({
            "model_version": artifact["model_version"],
            "algorithm": type(model).__name__,
            "n_estimators": model.n_estimators,
            "max_depth": model.max_depth,
            "min_samples_leaf": model.min_samples_leaf,
            "number_of_features": len(artifact["features"]),
            "training_wells": str(artifact["training_wells"]),
            "test_wells": str(artifact["test_wells"]),
        })

        # These are copied historical results, not a new evaluation.
        mlflow.log_metrics({
            "reported_test_mae_m_per_h": 14.34,
            "reported_test_rmse_m_per_h": 18.23,
            "reported_test_r2": 0.1547,
            "reported_baseline_mae_m_per_h": 17.70,
        })

        mlflow.set_tags({
            "run_type": "existing_model_documentation",
            "operationally_validated": "false",
            "model_sha256": fingerprint,
            "mud_density_assumption": artifact["mud_density_assumption"],
            "metrics_source": (
                "Existing evaluation report; rounded historical results"
            ),
        })

        mlflow.log_artifact(str(model_path), artifact_path="model_package")
        mlflow.log_artifact(str(report_path), artifact_path="evaluation")
        mlflow.log_dict(
            {"features": artifact["features"]},
            "model_package/features.json",
        )

        print("Tracking record created.")
        print("Run ID:", run.info.run_id)


if __name__ == "__main__":
    main()