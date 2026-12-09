
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# Load dataset
d = load_digits()
X = d.images.reshape(-1,8,8,1) / 16.0
Y = d.target

# Split data
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2
)

# Create CNN
model = Sequential([
    Conv2D(16, (3,3), activation='relu', input_shape=(8,8,1)),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(10, activation='softmax')
])

# Compile and train
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.fit(X_train, Y_train, epochs=10)

# Evaluate and predict
print("Accuracy:", model.evaluate(X_test, Y_test)[1])
print("Prediction:", model.predict(X_test[:1]).argmax())

# Display image
plt.imshow(X_test[0].reshape(8,8), cmap='gray')
plt.show()