
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Load dataset
(X_train, Y_train), (X_test, Y_test) = tf.keras.datasets.fashion_mnist.load_data()

# Select small dataset
X_train = tf.convert_to_tensor(X_train[:500, ..., None])
X_test = tf.convert_to_tensor(X_test[:100, ..., None])

# Convert to RGB and resize
X_train = tf.image.grayscale_to_rgb(X_train)
X_test = tf.image.grayscale_to_rgb(X_test)

X_train = tf.image.resize(X_train, (96, 96))
X_test = tf.image.resize(X_test, (96, 96))

# Preprocess images
X_train = preprocess_input(X_train)
X_test = preprocess_input(X_test)

# Load pretrained MobileNetV2
base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(96,96,3))
base.trainable = False

# Create model
model = Sequential([
    base,
    GlobalAveragePooling2D(),
    Dense(10, activation='softmax')
])

# Compile and train
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, Y_train[:500], epochs=2)

# Evaluate
model.evaluate(X_test, Y_test[:100])



