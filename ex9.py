
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input

# Load dataset
(X_train, Y_train), (X_test, Y_test) = tf.keras.datasets.mnist.load_data()

X_train = tf.convert_to_tensor(X_train[:500, ..., None])
X_test = tf.convert_to_tensor(X_test[:100, ..., None])

# Convert to RGB and resize
X_train = tf.image.grayscale_to_rgb(X_train)
X_test = tf.image.grayscale_to_rgb(X_test)

X_train = tf.image.resize(X_train, (32, 32))
X_test = tf.image.resize(X_test, (32, 32))

# Preprocess
X_train = preprocess_input(X_train)
X_test = preprocess_input(X_test)

# Load VGG16
base = VGG16(weights='imagenet', include_top=False, input_shape=(32,32,3))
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

# Evaluate and predict
model.evaluate(X_test, Y_test[:100])
p = model.predict(X_test[:1])
print("Predicted class:", p.argmax())

# Display image
plt.imshow(X_test[0])
plt.show()
