import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

def scale_data(x1, x2, y):
    n = len(x1)
    for i in range(n):
        x1[i] = (x1[i] - min_x1) / (max_x1 - min_x1)
        x2[i] = (x2[i] - min_x2) / (max_x2 - min_x2)
        y[i] = (y[i] - min_y) / (max_y - min_y) 
    return x1, x2, y

def compute_gradient(x1, x2, y, w1, w2, b, lamda):
    n = len(y)
    dw1, dw2, db = 0, 0, 0
    for i in range(n):
        y_pred = w1 * x1[i] + w2 * x2[i] + b
        dw1 += (y_pred - y[i]) * x1[i]
        dw2 += (y_pred - y[i]) * x2[i]
        db  += (y_pred - y[i])
    
    dw1 += lamda * w1 
    dw2 += lamda * w2
        
    return dw1 / n, dw2 / n, db / n

def loss_function(x1, x2, w1, w2, y, b, lamda):
    n = len(y)
    lf = 0
    for i in range(n):
        y_pred = w1 * x1[i] + w2 * x2[i] + b
        lf += (y[i] - y_pred) ** 2
    lf += lamda * (w1 ** 2 + w2 ** 2)
    return lf / (2 * n)

def gradient_descent(x1, x2, y, w1_in, w2_in, b_in, 
                     learning_rate, loop, compute_gradient, lamda):
    w1, w2, b = w1_in, w2_in, b_in
    losses = []
    for i in range(loop):
        gradw1, gradw2, gradb = compute_gradient(x1, x2, y, w1, w2, b, lamda)
        b  -= learning_rate * gradb
        w1 -= learning_rate * gradw1
        w2 -= learning_rate * gradw2
        loss = loss_function(x1, x2, w1, w2, y, b, lamda)
        losses.append(loss)
        if loss < 1e-6: break
    return w1, w2, b, losses

def normalize_data(w1, w2, b):
    w1_norm = w1 * (max_y - min_y) / (max_x1 - min_x1)  
    w2_norm = w2 * (max_y - min_y) / (max_x2 - min_x2)
    b_norm  = min_y + b * (max_y - min_y) - w1_norm * min_x1 - w2_norm * min_x2
    return w1_norm, w2_norm, b_norm

df = pd.read_csv(r"D:\python\machinelearning\linear_regression\housing-dataset.csv")
x1 = df['area'].tolist()
x2 = df['bedrooms'].tolist()
y  = df['price'].tolist() 

max_x1, max_x2, max_y = max(x1), max(x2), max(y)
min_x1, min_x2, min_y = min(x1), min(x2), min(y)

w1_init, w2_init, b_init = 0, 0, 0
loop = 10000
learning_rate = 0.1
lamda = 0.01

x1_scaled, x2_scaled, y_scaled = scale_data(x1.copy(), x2.copy(), y.copy())

w1, w2, b, losses = gradient_descent(x1_scaled, x2_scaled, y_scaled, 
                                     w1_init, w2_init, b_init, learning_rate, 
                                     loop, compute_gradient, lamda)

w1_real, w2_real, b_real = normalize_data(w1, w2, b)

print("Weights:", w1_real, w2_real, b_real)
print(losses[loop - 1])

# ---- Vẽ Loss ----
plt.figure(figsize=(6,4))
plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss over epochs")
plt.show()

# ---- Vẽ dữ liệu và mặt phẳng hồi quy ----
fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')

# Scatter dữ liệu thật
ax.scatter(x1, x2, y, c='r', marker='o', label='Data')

# Tạo lưới để vẽ mặt phẳng
x1_grid, x2_grid = np.meshgrid(np.linspace(min_x1, max_x1, 20),
                               np.linspace(min_x2, max_x2, 20))
y_grid = w1_real * x1_grid + w2_real * x2_grid + b_real

ax.plot_surface(x1_grid, x2_grid, y_grid, color='b', alpha=0.5)

ax.set_xlabel("Area")
ax.set_ylabel("Bedrooms")
ax.set_zlabel("Price")
ax.set_title("Linear Regression Plane")
ax.legend()
plt.show()