
import tensorflow as tf
from sklearn.datasets import load_digits
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input

# Load dataset
digits = load_digits()
X = digits.images[:500]
Y = digits.target[:500]

# Convert to RGB and resize
X = tf.convert_to_tensor(X[..., None])
X = tf.image.grayscale_to_rgb(X)
X = tf.image.resize(X, (96, 96))
X = preprocess_input(X * (255.0 / 16.0))

# Load pretrained VGG16
base = VGG16(weights='imagenet', include_top=False,
              input_shape=(96, 96, 3))
base.trainable = False

# Create model
model = Sequential([
    base,
    GlobalAveragePooling2D(),
    Dense(10, activation='softmax')
])

# Compile model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train model
model.fit(X, Y, epochs=2)

# Evaluate model
model.evaluate(X, Y)
