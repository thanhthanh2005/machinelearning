import pandas as pd
import random
import matplotlib.pyplot as plt  

def compute_loss(x, y, w, b):
    n = len(x)
    total_loss = 0
    for i in range(n):
        y_pred = w * x[i] + b
        total_loss += (y[i] - y_pred) ** 2
    return total_loss / (2 * n)  

def stochastic_gradient_descent(x, y, w, b, learning_rate, epochs):
    n = len(x)
    loss_history = []
    indices = list(range(n))
    for epoch in range(epochs):
        random.shuffle(indices)  
        sum_dw = 0
        sum_db = 0
        for i in range(n):
            idx = indices[i]
            y_pred = w * x[idx] + b
            error = y_pred - y[idx]
            dw = error * x[idx]
            db = error
            # Cập nhật tham số
            w -= learning_rate * dw
            b -= learning_rate * db
            # Tích lũy gradient để kiểm tra hội tụ
            sum_dw += abs(dw)
            sum_db += abs(db)
        # Tính loss 
        current_loss = compute_loss(x, y, w, b)
        loss_history.append(current_loss)
        if abs(dw) < 1e-6 and abs(db) < 1e-6:
            print(f"Dừng sớm tại epoch {epoch}")
            break
    
    return w, b, loss_history

df = pd.read_csv(r"C:\python\gradient descent\house_price_data.csv")
x = df['x'].values  
y = df['y'].values


# Chuẩn hóa dữ liệu
max_x, max_y = max(x), max(y)
x_scaled = x / max_x
y_scaled = y / max_y

# Khởi tạo tham số và hyperparameters
w_init, b_init = 0.0, 0.0
learning_rate = 0.1
epochs = 102

w_scaled, b_scaled, loss_history = stochastic_gradient_descent(
    x_scaled, y_scaled, w_init, b_init, learning_rate, epochs)

# Scale ngược các tham số về đơn vị ban đầu
w_final = w_scaled * (max_y / max_x)
b_final = b_scaled * max_y

# In kết quả
print(f"w = {w_final:.6f}")
print(f"b = {b_final:.6f}")

# Vẽ đồ thị quá trình huấn luyện
plt.figure(figsize=(10, 5))
plt.plot(loss_history, label='Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss History')
plt.legend()
plt.grid(True)
plt.show()