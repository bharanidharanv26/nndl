import numpy as np

P = np.array([
    1, 1, 1,
    -1, -1, -1,
    1, 1, 1
])

W = np.outer(P, P)
np.fill_diagonal(W, 0)

X = np.array([
    1, 1, 1,
    1, -1, 1,
    1, 1, 1
])

for i in range(len(X)):
    net = np.dot(W[i], X)

    if net > 0:
        X[i] = 1
    elif net < 0:
        X[i] = -1

print(X.reshape(3, 3))