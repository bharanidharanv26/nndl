
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import TextVectorization, Embedding, SimpleRNN, Dense

# Load CSV
data = pd.read_csv("ex10.csv")
X = data["review"].astype(str).values
Y = data["sentiment"].values

# Convert text into numbers
vector = TextVectorization(output_sequence_length=10)
vector.adapt(X)

# Create RNN model
model = Sequential([
    vector,
    Embedding(vector.vocabulary_size(), 16, mask_zero=True),
    SimpleRNN(16),
    Dense(1, activation="sigmoid")
])

# Compile and train
model.compile(optimizer="adam",
              loss="binary_crossentropy",
              metrics=["accuracy"])

model.fit(X, Y, epochs=100)

# Predict sentiment
review = input("Enter a review: ")

p = model(tf.constant([review])).numpy()

print("Prediction:", p[0][0])

if p[0][0] >= 0.5:
    print("Positive Sentiment")
else:
    print("Negative Sentiment")