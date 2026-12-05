
import numpy as np

# Input patterns
X = np.array([
    [1, 1, 0, 0],
    [1, 1, 1, 0],
    [0, 0, 1, 1],
    [0, 1, 1, 1]
])

categories = []
vigilance = 0.6

# Training
for x in X:
    found = False

    for i in range(len(categories)):
        c = categories[i]

        similarity = np.sum(x * c) / np.sum(x)

        if similarity >= vigilance:
            categories[i] = np.minimum(x, c)
            found = True
            break

    if not found:
        categories.append(x.copy())

# Display result
print("Number of Categories:", len(categories))
print("Categories:")

for c in categories:
    print(c)
