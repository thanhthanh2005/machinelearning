import pandas as pd
import random
import matplotlib.pyplot as plt

def compute_gradient(x1, x2, y, w1, w2, b):
    n = len(y)
    dw1, dw2, db = 0, 0, 0
    for i in range(n):
        y_pred = w1 * x1[i] + w2 * x2[i] + b
        error = y_pred - y[i]  # Sửa thành y_pred - y[i] (đúng công thức gradient)
        dw1 += error * x1[i]
        dw2 += error * x2[i]
        db += error
    return dw1 / n, dw2 / n, db / n

def loss_function(x1, x2, w1, w2, y, b):
    n = len(y)
    lf = 0
    for i in range(n):
        y_pred = w1 * x1[i] + w2 * x2[i] + b
        lf += (y_pred - y[i]) ** 2  # Sửa thành (y_pred - y[i])^2 (MSE)
    return lf / (2 * n)

def minibatch_gd(x1, x2, y, w1, w2, b, epochs, learning_rate, batch_size):
    n = len(y)
    loss_history = []
    for _ in range(epochs):
        # Shuffle dữ liệu đồng bộ bằng cách ghép lại và shuffle
        combined = list(zip(x1, x2, y))
        random.shuffle(combined)
        x1_shuffled, x2_shuffled, y_shuffled = zip(*combined)
        
        for i in range(0, n, batch_size):
            # Lấy batch hiện tại
            x1_batch = x1_shuffled[i:i + batch_size]
            x2_batch = x2_shuffled[i:i + batch_size]
            y_batch = y_shuffled[i:i + batch_size]
            
            dw1, dw2, db = 0, 0, 0
            m = len(x1_batch)
            for j in range(m):
                y_pred = w1 * x1_batch[j] + w2 * x2_batch[j] + b
                error = y_pred - y_batch[j]  # Gradient đúng
                dw1 += error * x1_batch[j]
                dw2 += error * x2_batch[j]
                db += error
            
            # Cập nhật trọng số
            w1 -= learning_rate * (dw1 / m)
            w2 -= learning_rate * (dw2 / m)
            b -= learning_rate * (db / m)
        
        # Tính loss sau mỗi epoch
        lf = loss_function(x1, x2, w1, w2, y, b)
        loss_history.append(lf)
    return w1, w2, b, loss_history

def scale_data(x1, x2, y):
    min_x1, max_x1 = min(x1), max(x1)
    min_x2, max_x2 = min(x2), max(x2)
    min_y, max_y = min(y), max(y)

    x1_scaled = [(i - min_x1) / (max_x1 - min_x1) for i in x1]
    x2_scaled = [(i - min_x2) / (max_x2 - min_x2) for i in x2]
    y_scaled = [(i - min_y) / (max_y - min_y) for i in y]

    return x1_scaled, x2_scaled, y_scaled, min_x1, max_x1, min_x2, max_x2, min_y, max_y

# --- Đọc dữ liệu ---
df = pd.read_csv(r"C:\python\gradient descent\house_price_data.csv")

# Chuyển thành list
x1 = df['area'].tolist()
x2 = df['bedrooms'].tolist()
y = df['price'].tolist()

# --- Scale dữ liệu ---
x1_scaled, x2_scaled, y_scaled, min_x1, max_x1, min_x2, max_x2, min_y, max_y = scale_data(x1, x2, y)

# --- Khởi tạo ---
w1_init = 0
w2_init = 0
b_init = 0
epochs = 50
learning_rate = 0.1
batch_size = 32

# --- Huấn luyện ---
w1, w2, b, loss_func = minibatch_gd(x1_scaled, x2_scaled, y_scaled,
                                    w1_init, w2_init, b_init,
                                    epochs, learning_rate, batch_size)

# --- Khôi phục hệ số thực ---
w1_real = w1 * (max_y - min_y) / (max_x1 - min_x1)
w2_real = w2 * (max_y - min_y) / (max_x2 - min_x2)
b_real = (min_y + b * (max_y - min_y)) - (w1_real * min_x1 + w2_real * min_x2)  # Sửa công thức b_real

# --- Kết quả ---
print("Kết quả huấn luyện:")
print(f"w1 = {w1_real}")
print(f"w2 = {w2_real}")
print(f"b = {b_real}")
print("Loss qua từng epoch:")
for i, l in enumerate(loss_func):
    print(f"Epoch {i+1}: {l}")

# --- Vẽ đồ thị loss ---
plt.plot(range(1, len(loss_func)+1), loss_func, marker='o')
plt.title("Loss theo số epoch")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()