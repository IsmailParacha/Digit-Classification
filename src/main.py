import os

from data_loader import load_digit_data
from train_models import get_models
from evaluate import evaluate_models
from plots import plot_model_comparison, plot_confusion_matrix, plot_learning_curve


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("reports/figures", exist_ok=True)

    print("Loading dataset...")
    X_train, X_test, y_train, y_test, images, target_names = load_digit_data()

    print(f"Training samples: {X_train.shape}")
    print(f"Testing samples: {X_test.shape}")

    models = get_models()

    print("\nTraining and evaluating models...")
    results_df, trained_models = evaluate_models(
        models,
        X_train,
        X_test,
        y_train,
        y_test
    )

    print("\nFinal Results:")
    print(results_df)

    results_df.to_csv("results/metrics.csv", index=False)

    plot_model_comparison(results_df)

    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]

    print(f"\nBest model: {best_model_name}")

    plot_confusion_matrix(
        best_model,
        X_test,
        y_test,
        best_model_name
    )

    X_full = list(X_train) + list(X_test)
    y_full = list(y_train) + list(y_test)

    plot_learning_curve(
        best_model,
        X_full,
        y_full,
        best_model_name
    )

    print("\nProject completed successfully.")
    print("Results saved in results/ and reports/figures/")


if __name__ == "__main__":
    main()