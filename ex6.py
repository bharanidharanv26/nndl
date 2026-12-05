
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# Load MNIST dataset
(X_train, Y_train), (X_test, Y_test) = tf.keras.datasets.mnist.load_data()

# Reshape and normalize images
X_train = X_train.reshape(-1, 28, 28, 1) / 255.0
X_test = X_test.reshape(-1, 28, 28, 1) / 255.0

# Create CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])

# Compile model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train model
model.fit(X_train, Y_train, epochs=5)

# Evaluate model
loss, accuracy = model.evaluate(X_test, Y_test)
print("Test Accuracy:", accuracy)

# Predict an image
prediction = model.predict(X_test[:1])
print("Predicted Digit:", prediction.argmax())

# Display image
plt.imshow(X_test[0].reshape(28, 28), cmap='gray')
plt.title("Predicted Digit: " + str(prediction.argmax()))
plt.show()
