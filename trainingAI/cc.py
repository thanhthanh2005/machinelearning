x = [147, 150, 153, 158, 163, 165, 168, 170, 173, 175, 178, 180, 183]
y = [49, 50, 51, 54, 58, 59, 60, 62, 63, 64, 66, 67, 68]

x_scale = [xi / max(x) for xi in x]
y_scale = [yi / max(y) for yi in y]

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

        if i % 1000 == 0:
            loss = sum((w * x[j] + b - y[j]) ** 2 for j in range(len(x))) / (2 * len(x))
            print(f"Iter {i}: Loss = {loss:.6f}, w = {w:.6f}, b = {b:.6f}")

    return w, b

w_init = 0
b_init = 0
loop = 10000
learning_rate = 0.001

w, b = gradient_descent(x_scale, y_scale, w_init, b_init, learning_rate, loop, compute_gradient)

w_original = w * (max(y) / max(x))
b_original = b * max(y)

print(w_original, b_original)
