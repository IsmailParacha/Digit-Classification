from data_loader import load_digit_data

X_train, X_test, y_train, y_test, images, target_names = load_digit_data()

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)
print("Images:", images.shape)
print("Classes:", target_names)