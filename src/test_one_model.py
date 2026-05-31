from data_loader import load_digit_data
from train_models import get_models
from sklearn.metrics import accuracy_score

X_train, X_test, y_train, y_test, images, target_names = load_digit_data()

models = get_models()

model = models["RBF SVM"]

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("RBF SVM Accuracy:", accuracy)