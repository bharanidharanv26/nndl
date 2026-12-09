
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# Load dataset
digits = load_digits()
X = digits.images.reshape(-1, 8, 8, 1) / 16.0
Y = digits.target

# Split dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# Create CNN model
model = Sequential([
    Conv2D(16, (3,3), activation='relu', input_shape=(8,8,1)),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(10, activation='softmax')
])

# Compile model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train model
model.fit(X_train, Y_train, epochs=10)

# Evaluate model
loss, accuracy = model.evaluate(X_test, Y_test)
print("Accuracy:", accuracy)

# Predict digit
p = model.predict(X_test[:1])
print("Predicted Digit:", p.argmax())

# Display image
plt.imshow(X_test[0].reshape(8,8), cmap='gray')
plt.show()
