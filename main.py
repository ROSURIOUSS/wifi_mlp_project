from pathlib import Path

import pandas as pd

from analysis_rules import calculate_expected
from data_loader import (
    load_analysis_data,
    load_training_data,
    normalize_data,
    prepare_data
)
from neural_network import NeuralNetwork


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"


def create_results_table(original_data, expected, probabilities, predictions):
    result = original_data[["Download", "Upload", "PacketLoss"]].copy()
    result["Expected"] = expected.to_numpy()
    result["Probability"] = probabilities["O1"].to_numpy()
    result["Prediction"] = predictions["O1"].to_numpy()
    result["Correct"] = result["Expected"] == result["Prediction"]
    return result


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    training_data = load_training_data()
    X, y = prepare_data(training_data)
    X_norm, minimum, maximum = normalize_data(X)

    print("Первые строки нормализованных данных:")
    print(X_norm.head())

    network = NeuralNetwork()
    network.train(X_norm, y, epochs=10000)

    train_probabilities = network.predict_proba(X_norm)
    train_predictions = network.predict(X_norm)
    train_results = create_results_table(
        training_data,
        y["O1"].rename("Expected"),
        train_probabilities,
        train_predictions
    )
    train_results.to_csv(
        OUTPUT_DIR / "wifi_training_results.csv",
        index=False
    )

    print("\nРезультаты на обучающих данных:")
    print(train_results.to_string(index=False))
    print(
        "\nТочность на обучающих данных:",
        f"{train_results['Correct'].mean() * 100:.2f}%"
    )

    analysis_data = load_analysis_data()
    X_analysis = analysis_data[["Download", "Upload", "PacketLoss"]]
    _, X_analysis_norm = normalize_data(X, X_analysis)

    expected_analysis = calculate_expected(analysis_data)
    y_analysis = expected_analysis.to_frame(name="O1")

    analysis_probabilities = network.predict_proba(X_analysis_norm)
    analysis_predictions = network.predict(X_analysis_norm)

    analysis_results = create_results_table(
        analysis_data,
        expected_analysis,
        analysis_probabilities,
        analysis_predictions
    )
    analysis_results.to_csv(
        OUTPUT_DIR / "wifi_analysis_results.csv",
        index=False
    )

    print("\nРезультаты на новых данных:")
    print(analysis_results.to_string(index=False))
    print(
        "\nТочность на новых данных:",
        f"{analysis_results['Correct'].mean() * 100:.2f}%"
    )

    print("\nРезультаты сохранены в папке output.")


if __name__ == "__main__":
    main()
