import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

from data_loader import load_digit_data
from train_models import get_models


def preprocess_custom_image(image_path, invert=True):
    """
    Convert a custom image into the same format as sklearn digits dataset.

    sklearn digits dataset format:
    - 8x8 grayscale image
    - pixel values between 0 and 16
    - shape: (1, 64)
    """

    # Open image and convert to grayscale
    image = Image.open(image_path).convert("L")

    # Invert image if background is white and digit is black
    # sklearn digits usually have dark background and bright digit
    if invert:
        image = ImageOps.invert(image)

    # Resize to 8x8 pixels
    image = image.resize((8, 8))

    # Convert image to numpy array
    image_array = np.array(image)

    # Scale pixel values from 0-255 to 0-16
    image_array = image_array / 255.0 * 16.0

    # Flatten 8x8 image into 64 features
    image_flattened = image_array.reshape(1, -1)

    return image_flattened, image_array


def predict_digit(image_path):
    """
    Train the best model and predict digit from custom image.
    """

    # Load dataset
    X_train, X_test, y_train, y_test, images, target_names = load_digit_data()

    # Get models
    models = get_models()

    # Use RBF SVM because it usually performs very well on this dataset
    model = models["RBF SVM"]

    # Train model
    model.fit(X_train, y_train)

    # Preprocess custom image
    custom_digit, processed_image = preprocess_custom_image(
        image_path=image_path,
        invert=True
    )

    # Predict
    prediction = model.predict(custom_digit)

    print("Predicted digit:", prediction[0])

    # Show processed 8x8 image
    plt.imshow(processed_image, cmap="gray")
    plt.title(f"Predicted Digit: {prediction[0]}")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    image_path = "data/custom_digits/image.png"
    predict_digit(image_path)