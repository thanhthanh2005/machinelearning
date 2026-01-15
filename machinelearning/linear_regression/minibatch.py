import pandas as pd
import random
import matplotlib.pyplot as plt

def scale_data(x1, x2, y):
    n = len(x1)
    for i in range(n):
        x1[i] = (x1[i] - min_x1) / (max_x1 - min_x1)
        x2[i] = (x2[i] - min_x2) / (max_x2 - min_x2)
        y[i] = (y[i] - min_y) / (max_y - min_y) 
    return x1, x2, y

def compute_gradient(x1, x2, y, w1, w2, b):
    n = len(y)
    dw1, dw2, db = 0, 0, 0
    for i in range(n):
        y_pred = w1 * x1[i] + w2 * x2[i] + b
        dw1 += (y_pred - y[i]) * x1[i]
        dw2 += (y_pred - y[i]) * x2[i]
        db += y_pred - y[i]
    return dw1 / n, dw2 / n, db / n

def loss_function(x1, x2, w1, w2, y, b):
    n = len(y)
    lf = 0
    for i in range(n):
        y_pred = w1 * x1[i] + w2 * x2[i] + b
        lf += (y[i] - y_pred) ** 2
    return lf / (2 * n)

def minibatch_gd(x1, x2, y, w1, w2, b, epochs, learning_rate, batch_size):
    n = len(y)
    loss_history = []
    for _ in range(epochs):
        sub_arr = list(range(n))
        random.shuffle(sub_arr)
        for i in range(0, n, batch_size):
            batch_index = sub_arr[i : i + batch_size]
            m = len(batch_index)
            dw1, dw2, db = 0, 0, 0
            for j in batch_index:
                y_pred = w1 * x1[j] + w2 * x2[j] + b
                error = y_pred - y[j]
                dw1 += error * x1[j]
                dw2 += error * x2[j]
                db += error
            dw1 /= m
            dw2 /= m
            db /= m
            w1 -= learning_rate * dw1
            w2 -= learning_rate * dw2
            b -= learning_rate * db
        lf = loss_function(x1, x2, w1, w2, y, b)
        loss_history.append(lf)
    return w1, w2, b, loss_history


df = pd.read_csv(r"D:\python\machinelearning\linear_regression\housing-dataset.csv")

x1 = df['area'].tolist()
x2 = df['bedrooms'].tolist()
y = df['price'].tolist()

max_x1, max_x2, max_y = max(x1), max(x2), max(y)
min_x1, min_x2, min_y = min(x1), min(x2), min(y)

x1_scaled, x2_scaled, y_scaled = scale_data(x1, x2, y)

w1_init = 0
w2_init = 0
b_init = 0
loop = 1000
learning_rate = 0.1
batch_size = 16

w1, w2, b, loss_func = minibatch_gd(x1_scaled, x2_scaled, y_scaled,
                                    w1_init, w2_init, b_init,
                                    loop, learning_rate, batch_size)

w1_real = w1 * (max_y - min_y) / (max_x1 - min_x1)
w2_real = w2 * (max_y - min_y) / (max_x2 - min_x2)
b_real = min_y + b * (max_y - min_y) - w1_real * min_x1 - w2_real * min_x2

print("Kết quả huấn luyện:")
print(f"w1 = {w1_real}")
print(f"w2 = {w2_real}")
print(f"b = {b_real}")
print(loss_func[loop - 1])

plt.plot(range(1, len(loss_func) + 1), loss_func, marker='o')
plt.title("Loss theo số epoch")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()
