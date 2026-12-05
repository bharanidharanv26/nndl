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

# Add hidden and output layers
model.add(Dense(16, activation='relu',
                input_shape=(X.shape[1],)))

model.add(Dense(8, activation='relu'))

model.add(Dense(1, activation='sigmoid'))

# Compile model
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Train model
model.fit(X, Y, epochs=100, batch_size=8)

# Evaluate model
loss, accuracy = model.evaluate(X, Y)

print("Accuracy:", accuracy)