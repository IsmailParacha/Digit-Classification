import os
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import learning_curve
import numpy as np


def plot_model_comparison(results_df, save_path="results/model_comparison.png"):
    """
    Plot model comparison using F1 score.
    """

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.figure(figsize=(10, 6))
    plt.bar(results_df["Model"], results_df["F1 Score"])
    plt.xticks(rotation=45, ha="right")
    plt.xlabel("Machine Learning Models")
    plt.ylabel("F1 Score")
    plt.title("Model Comparison Based on F1 Score")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_confusion_matrix(model, X_test, y_test, model_name, save_dir="reports/figures"):
    """
    Save confusion matrix for a selected model.
    """

    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(8, 6))
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/confusion_matrix_{model_name.replace(' ', '_')}.png")
    plt.close()


def plot_learning_curve(model, X, y, model_name, save_dir="reports/figures"):
    """
    Plot learning curve to analyze underfitting and overfitting.
    """

    os.makedirs(save_dir, exist_ok=True)

    train_sizes, train_scores, validation_scores = learning_curve(
        model,
        X,
        y,
        cv=5,
        scoring="accuracy",
        train_sizes=np.linspace(0.1, 1.0, 5),
        n_jobs=-1
    )

    train_mean = train_scores.mean(axis=1)
    validation_mean = validation_scores.mean(axis=1)

    plt.figure(figsize=(8, 6))
    plt.plot(train_sizes, train_mean, marker="o", label="Training Accuracy")
    plt.plot(train_sizes, validation_mean, marker="o", label="Validation Accuracy")
    plt.xlabel("Training Set Size")
    plt.ylabel("Accuracy")
    plt.title(f"Learning Curve - {model_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/learning_curve_{model_name.replace(' ', '_')}.png")
    plt.close()