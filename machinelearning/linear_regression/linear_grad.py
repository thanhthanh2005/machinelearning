import pandas as pd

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

def gradient_descent(x1, x2, y, w1_in, w2_in, b_in, 
                     learning_rate, loop, compute_gradient):
    w1 = w1_in
    w2 = w2_in
    b = b_in
    for i in range(loop):
        gradw1, gradw2, gradb = compute_gradient(x1, x2, 
                                                 y, w1, w2, b)
        b -= learning_rate * gradb
        w1 -= learning_rate * gradw1
        w2 -= learning_rate * gradw2
        loss = loss_function(x1, x2, w1, w2, y, b)
        if loss < 1e-6: break
    return w1, w2, b

def normalize_data(w1, w2, b):
    w1_norm = w1 * (max_y - min_y) / (max_x1 - min_x1)  
    w2_norm = w2 * (max_y - min_y) / (max_x2 - min_x2)
    b_norm = min_y + b * (max_y - min_y) - w1_norm * min_x1 - w2_norm * min_x2
    return w1_norm, w2_norm, b_norm


df = pd.read_csv(r"D:\python\gradient descent\house_price_data.csv")
x1 = df['area'].tolist()
x2 = df['bedrooms'].tolist()
y = df['price'].tolist() 

max_x1, max_x2, max_y = max(x1), max(x2), max(y)
min_x1, min_x2, min_y = min(x1), min(x2), min(y)

w1_init = 0
w2_init = 0
b_init = 0
loop = 10000
learning_rate = 0.01

x1_scaled, x2_scaled, y_scaled = scale_data(x1, x2, y)

w1, w2, b = gradient_descent(x1_scaled, x2_scaled, y_scaled, 
                             w1_init, w2_init, b_init, learning_rate, 
                             loop, compute_gradient)

w1_real, w2_real, b_real = normalize_data(w1, w2, b)

print(w1_real)
print(w2_real)
print(b_real)



