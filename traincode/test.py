import pandas as pd
import random
import matplotlib.pyplot as plt

def compute_loss(x, y, w, b):
    """Tính toán hàm mất mát MSE (không chia cho n)"""
    total_loss = 0
    for i in range(len(x)):
        y_pred = w * x[i] + b
        total_loss += (y[i] - y_pred)**2
    return total_loss / 2  # Chỉ chia 2 để đơn giản hóa đạo hàm

def stochastic_gradient_descent(x, y, w, b, learning_rate, epochs):
    """Thực hiện thuật toán SGD với learning rate lớn"""
    loss_history = []
    
    for epoch in range(epochs):
        # Xáo trộn dữ liệu mỗi epoch
        indices = list(range(len(x)))
        random.shuffle(indices)
        
        for i in indices:
            # Tính toán gradient cho từng điểm dữ liệu
            y_pred = w * x[i] + b
            error = y_pred - y[i]
            dw = error * x[i]
            db = error
            
            # Cập nhật tham số với learning rate lớn
            w -= learning_rate * dw
            b -= learning_rate * db
        
        # Ghi lại loss sau mỗi epoch
        loss = compute_loss(x, y, w, b)
        loss_history.append(loss)
        
        print(f"Epoch {epoch}: w = {w:.4f}, b = {b:.4f}, loss = {loss:.4f}")
    
    return w, b, loss_history

# Đọc dữ liệu (không chuẩn hóa)
df = pd.read_csv('C:/Users/thanh/OneDrive - Hanoi University of Science and Technology/Documents/python/traincode/train.csv')
x = df['x'].tolist()
y = df['y'].tolist()

# Khởi tạo tham số
w_init, b_init = 0.0, 0.0
learning_rate = 0.01  # Learning rate lớn để thấy rõ dao động
epochs = 100

# Huấn luyện mô hình
w_final, b_final, loss_history = stochastic_gradient_descent(
    x, y, w_init, b_init, learning_rate, epochs)

# Vẽ đồ thị loss
plt.figure(figsize=(10, 5))
plt.plot(loss_history, 'r-', linewidth=1)
plt.title('Loss History (SGD không chuẩn hóa, lr=0.1)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True)
plt.show()

print("\nKết quả cuối cùng:")
print(f"w = {w_final:.6f}")
print(f"b = {b_final:.6f}")