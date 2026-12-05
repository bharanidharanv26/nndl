import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Read dataset
data = pd.read_csv("a.csv")

# Separate input and output
X = data.iloc[:, :-1].values
Y = data.iloc[:, -1].values

# Create model
model = Sequential()

# Add perceptron layer
model.add(Dense(1, activation='sigmoid',
                input_shape=(X.shape[1],)))

# Compile model
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Train model
model.fit(X, Y, epochs=100)

# Predict output
P = model.predict(X)

print("Predictions:")
print(P)