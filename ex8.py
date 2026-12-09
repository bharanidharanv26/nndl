
from sklearn.datasets import load_digits
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense

# Load dataset
d = load_digits()
X = d.images.reshape(-1,64) / 16.0
Y = d.target

# Split digits
X1, Y1 = X[Y<5], Y[Y<5]
X2, Y2 = X[Y>=5], Y[Y>=5]-5

# Train old model
base = Sequential([Dense(32, activation='relu', input_shape=(64,))])
model1 = Sequential([base, Dense(5, activation='softmax')])
model1.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
model1.fit(X1, Y1, epochs=10, verbose=0)

# Freeze and reuse
base.trainable = False
model2 = Sequential([base, Dense(5, activation='softmax')])
model2.compile(optimizer='adam', loss='sparse_categorical_crossentropy',
               metrics=['accuracy'])

# Train new model
model2.fit(X2, Y2, epochs=10, verbose=0)

# Evaluate
model2.evaluate(X2, Y2)