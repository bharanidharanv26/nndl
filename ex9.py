
from sklearn.datasets import load_digits
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense

# Load dataset
d = load_digits()
X = d.images.reshape(-1, 64) / 16.0
Y = d.target

# Split digits
X1, Y1 = X[Y < 5], Y[Y < 5]
X2, Y2 = X[Y >= 5], Y[Y >= 5] - 5

# Pre-train model
base = Sequential([
    Dense(32, activation='relu', input_shape=(64,)),
    Dense(5, activation='softmax')
])

base.compile(optimizer='adam',
             loss='sparse_categorical_crossentropy')
base.fit(X1, Y1, epochs=10, verbose=0)

# Fine-tuning model
base.trainable = True
model = Sequential([base])
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train on new digits
model.fit(X2, Y2, epochs=10, verbose=0)

# Evaluate
model.evaluate(X2, Y2)