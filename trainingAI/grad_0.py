import numpy as np
def gradw(x, y, n, w, b):
    f = 0
    for j in range(n):
        f += (w * x[j] + b - y[j]) * x[j]
    return f / n

def gradb(x, y, n, w, b):
    f = 0
    for j in range(n):
        f += (w * x[j] + b - y[j])
    return f / n

x = [147, 150, 153, 158, 163, 165, 168, 170, 173, 175, 178, 180, 183]
y = [49, 50, 51, 54, 58, 59, 60, 62, 63, 64, 66, 67, 68]

n = len(x)

alpha = 0.001
w = 0
b = 0
loop = 1000
for _ in range(loop):
    tmp_w = w - alpha * gradw(x, y, n, w, b)
    tmp_b = b - alpha * gradb(x, y, n, w, b)
    w = tmp_w
    b = tmp_b

print(w, b)