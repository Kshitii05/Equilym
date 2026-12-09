import argparse
import json
from math import isfinite
from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path(__file__).resolve().with_name("model.joblib")


def finite_float(value):
    try:
        measurement = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{value!r} is not a number") from error
    if not isfinite(measurement):
        raise argparse.ArgumentTypeError(f"{value!r} must be finite")
    return measurement


def main():
    parser = argparse.ArgumentParser(
        description="Predict a wine cultivar from 13 chemical measurements."
    )
    parser.add_argument(
        "measurements",
        metavar="VALUE",
        nargs=13,
        type=finite_float,
        help="provide all measurements in the feature order listed in README.md",
    )
    arguments = parser.parse_args()

    try:
        model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        parser.exit(1, "model.joblib was not found. Run python train.py first.\n")

    sample = pd.DataFrame([arguments.measurements], columns=model.feature_names_in_)
    cultivar_id = int(model.predict(sample)[0])
    probabilities = model.predict_proba(sample)[0]
    result = {
        "cultivar_id": cultivar_id,
        "class_probabilities": {
            int(class_id): float(probability)
            for class_id, probability in zip(model.classes_, probabilities)
        },
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
