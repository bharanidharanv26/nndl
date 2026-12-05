
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Load dataset
(X_train, Y_train), (X_test, Y_test) = tf.keras.datasets.mnist.load_data()

# Normalize data
X_train = X_train.reshape(-1, 784) / 255.0
X_test = X_test.reshape(-1, 784) / 255.0

# Try different learning rates
for lr in [0.01, 0.001, 0.0001]:

    # Create model
    model = Sequential([
        Dense(128, activation='relu', input_shape=(784,)),
        Dense(10, activation='softmax')
    ])

    # Compile model with learning rate
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Train model
    model.fit(X_train, Y_train, epochs=3, batch_size=32, verbose=0)

    # Evaluate model
    loss, accuracy = model.evaluate(X_test, Y_test, verbose=0)

    print("Learning Rate:", lr)
    print("Accuracy:", accuracy)
