import matplotlib.pyplot as plt

from data_loader import load_digit_data
from train_models import get_models

X_train, X_test, y_train, y_test, images, target_names = load_digit_data()

models = get_models()
model = models["RBF SVM"]

model.fit(X_train, y_train)

sample_index = 0

sample = X_test[sample_index].reshape(1, -1)
prediction = model.predict(sample)

print("Predicted digit:", prediction[0])
print("Actual digit:", y_test[sample_index])

plt.imshow(X_test[sample_index].reshape(8, 8), cmap="gray")
plt.title(f"Predicted: {prediction[0]}, Actual: {y_test[sample_index]}")
plt.show()