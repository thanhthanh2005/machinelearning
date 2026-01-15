import matplotlib.pyplot as plt

# 1. Dữ liệu gốc
x = [147, 150, 153, 158, 163, 165, 168, 170, 173, 175, 178, 180, 183]
y = [49, 50, 51, 54, 58, 59, 60, 62, 63, 64, 66, 67, 68]

# 2. Chuẩn hóa (scale về 0-1)
x_scale = [xi / max(x) for xi in x]
y_scale = [yi / max(y) for yi in y]

# 3. Hàm tính đạo hàm (gradient)
def compute_gradient(x, y, w, b):
    n = len(x)
    dw, db = 0, 0
    for i in range(n):
        y_pred = w * x[i] + b
        dw += (y_pred - y[i]) * x[i]
        db += y_pred - y[i]
    return dw / n, db / n

# 4. Hàm tính loss (MSE)
def compute_loss(x, y, w, b):
    n = len(x)
    loss = 0
    for i in range(n):
        y_pred = w * x[i] + b
        loss += (y[i] - y_pred) ** 2
    return loss / (2 * n)

# 5. Hàm gradient descent
def gradient_descent(x, y, w_in, b_in, learning_rate, loop, compute_gradient):
    w = w_in
    b = b_in
    loss_history = []

    for i in range(loop):
        gradw, gradb = compute_gradient(x, y, w, b)
        b -= learning_rate * gradb
        w -= learning_rate * gradw

        loss = compute_loss(x, y, w, b)
        loss_history.append(loss)

        if i % 1000 == 0:
            print(f"Iter {i}: Loss = {loss:.6f}, w = {w:.6f}, b = {b:.6f}")

    return w, b, loss_history

# 6. Huấn luyện
w_init = 0
b_init = 0
learning_rate = 0.001
loop = 10000

w, b, losses = gradient_descent(x_scale, y_scale, w_init, b_init, learning_rate, loop, compute_gradient)

# 7. Chuyển hệ số về thang đo ban đầu
w_original = w * (max(y) / max(x))
b_original = b * max(y)

print("\n--- Kết quả hồi quy ---")
print(f"Hệ số w (slope): {w_original:.4f}")
print(f"Hệ số b (bias) : {b_original:.4f}")



