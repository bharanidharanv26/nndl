
import tensorflow as tf
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Load dataset
digits = load_digits()
X = digits.images.reshape(-1, 64) / 16.0
Y = digits.target

# Split dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# Try different learning rates
for lr in [0.01, 0.001, 0.0001]:

    # Create model
    model = Sequential([
        Dense(64, activation='relu', input_shape=(64,)),
        Dense(10, activation='softmax')
    ])

    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Train model
    model.fit(X_train, Y_train, epochs=5, verbose=0)

    # Evaluate model
    loss, accuracy = model.evaluate(X_test, Y_test, verbose=0)

    print("Learning Rate:", lr)
    print("Accuracy:", accuracy)
