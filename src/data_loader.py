from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def load_digit_data(test_size=0.2, random_state=42):
    """
    Load handwritten digits dataset and split into train/test sets.

    Returns:
        X_train, X_test, y_train, y_test, images, target_names
    """

    digits = load_digits()

    X = digits.data          # Shape: (1797, 64)
    y = digits.target        # Labels: 0 to 9
    images = digits.images   # Shape: (1797, 8, 8)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    return X_train, X_test, y_train, y_test, images, digits.target_names