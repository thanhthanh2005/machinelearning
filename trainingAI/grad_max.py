import pandas as pd

def compute_gradient(x, y, w, b):
    n = len(x)
    dw, db = 0, 0
    for i in range(n):
        y_pred = w * x[i] + b
        dw += (y_pred - y[i]) * x[i]
        db += y_pred - y[i]
    return dw / n, db / n

def gradient_descent(x, y, w_in, b_in, learning_rate, loop, compute_gradient):
    w = w_in
    b = b_in
    for i in range(loop):
        gradw, gradb = compute_gradient(x, y, w, b)
        b -= learning_rate * gradb
        w -= learning_rate * gradw
    return w, b

#x = [147, 150, 153, 158, 163, 165, 168, 170, 173, 175, 178, 180, 183]
#y = [49, 50, 51, 54, 58, 59, 60, 62, 63, 64, 66, 67, 68]

df = pd.read_csv('data.csv')
x = df['x'].tolist()
y = df['y'].tolist()



x_scaled = [xi / max(x) for xi in x]
y_scaled = [yi / max(y) for yi in y]

w_init = 0
b_init = 0
loop = 100000
learning_rate = 0.1

w, b = gradient_descent(x_scaled, y_scaled, w_init, b_init, learning_rate, loop, compute_gradient)

print(w * max(y) / max(x), b * max(y))

