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

x_med = sum(x) / n
x_std = (sum((xi - x_med) ** 2 for xi in x) / n) ** 0.5
x_normalized = [(xi - x_med) / x_std for xi in x]

y_med = sum(y) / n
y_std = (sum((yi - y_med) ** 2 for yi in y) / n) ** 0.5
y_normalized = [(yi - y_med) / y_std for yi in y]

alpha = 0.1  
w = 0
b = 0
loop = 1000
for _ in range(loop):  
    tmp_w = w - alpha * gradw(x_normalized, y_normalized, n, w, b)
    tmp_b = b - alpha * gradb(x_normalized, y_normalized, n, w, b)
    w = tmp_w
    b = tmp_b

w_original = w * (y_std/x_std)
b_original = y_med + b * y_std - w * (y_std/x_std) * x_med

print(w_original, b_original)