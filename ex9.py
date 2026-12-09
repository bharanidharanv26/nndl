
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input

# Load dataset
(X_train, Y_train), (X_test, Y_test) = tf.keras.datasets.cifar10.load_data()

# Save original image
image = X_test[0]

# Preprocess images
X_train = preprocess_input(X_train[:1000])
X_test = preprocess_input(X_test[:200])

# Load pretrained VGG16
base = VGG16(weights='imagenet', include_top=False, input_shape=(32,32,3))
base.trainable = False

# Create model
model = Sequential([base, GlobalAveragePooling2D(), Dense(10, activation='softmax')])

# Compile and train
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(X_train, Y_train[:1000], epochs=3)

# Evaluate
model.evaluate(X_test, Y_test[:200])

# Predict and display image
p = model.predict(X_test[:1])
print("Predicted class:", p.argmax())

plt.imshow(image)
plt.show()
