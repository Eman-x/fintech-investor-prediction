"""Train the investor-conversion model and save it to disk.

Usage:
    python -m investor_prediction.train --data Datasets/Final_extracted_dataset.csv
"""

import argparse
import json
from pathlib import Path

import joblib
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from .config import DEFAULT_MODEL_PATH, RANDOM_STATE, TARGET_LABELS
from .data import load_dataset, split_features_target
from .pipeline import build_pipeline


def train(data_path: str, model_path: str = DEFAULT_MODEL_PATH) -> dict:
    df = load_dataset(data_path)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    target_names = [TARGET_LABELS[i] for i in sorted(TARGET_LABELS)]
    report = classification_report(
        y_test, y_pred, target_names=target_names, output_dict=True
    )

    out = Path(model_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out)

    metrics_path = out.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Path to the session CSV")
    parser.add_argument("--out", default=DEFAULT_MODEL_PATH, help="Model output path")
    args = parser.parse_args()

    report = train(args.data, args.out)
    accuracy = report["accuracy"]
    maybe_recall = report["Maybe"]["recall"]
    print(f"accuracy: {accuracy:.3f}")
    print(f"potential-investor (Maybe) recall: {maybe_recall:.3f}")
    print(f"model saved to {args.out}")


if __name__ == "__main__":
    main()
