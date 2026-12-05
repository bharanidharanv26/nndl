import tensorflow as tf

a = tf.constant([1, 2, 3])
b = tf.constant([2, 4, 6])

c = tf.add(a, b)

print("Result:", c)