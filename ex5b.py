
import numpy as np

# Input data
X = np.array([
    [1, 1],
    [1, 2],
    [2, 1],
    [8, 8],
    [9, 8],
    [8, 9]
])

# Initialize weights
W = np.random.rand(2, 2, 2)

# Training
for epoch in range(100):
    for x in X:

        # Find Best Matching Unit (BMU)
        d = np.linalg.norm(W - x, axis=2)
        bmu = np.unravel_index(np.argmin(d), d.shape)

        # Update BMU and neighbouring neurons
        for i in range(2):
            for j in range(2):
                if abs(i - bmu[0]) <= 1 and abs(j - bmu[1]) <= 1:
                    W[i, j] += 0.1 * (x - W[i, j])

# Display final weights
print("Final Weights:")
print(np.round(W, 2))
