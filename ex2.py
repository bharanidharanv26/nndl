import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

data = pd.read_csv("a.csv")

X = data.iloc[:, :-1].values
Y = data.iloc[:, -1].values

model = Sequential()

model.add(Dense(16, activation='relu',
                input_shape=(X.shape[1],)))

model.add(Dense(1))

model.compile(
    optimizer='adam',
    loss='mean_squared_error',
    metrics=['mae']
)

model.fit(X, Y, epochs=100, batch_size=8)

prediction = model.predict(X)

print(prediction)