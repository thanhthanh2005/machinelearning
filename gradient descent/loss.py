import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np 
from sklearn.linear_model import LinearRegression


# --- Hàm tính gradient ---
def compute_gradient(x1, x2, y, w1, w2, b):
    n = len(y)  # n là số mẫu
    dw1, dw2, db = 0, 0, 0
    for i in range(n):
        y_pred = w1 * x1[i] + w2 * x2[i] + b
        dw1 += (y_pred - y[i]) * x1[i]
        dw2 += (y_pred - y[i]) * x2[i]
        db += y_pred - y[i]
    return dw1 / n, dw2 / n, db / n

# --- Hàm tính loss ---
def loss_function(x1, x2, w1, w2, y, b):
    n = len(y)
    lf = 0
    for i in range(n):
        y_pred = w1 * x1[i] + w2 * x2[i] + b
        lf += (y[i] - y_pred) ** 2
    return lf / (2 * n)

# --- Thuật toán gradient descent ---
def gradient_descent(x1, x2, y, w1_in, w2_in, b_in, learning_rate, loop):
    w1 = w1_in
    w2 = w2_in
    b = b_in
    for i in range(loop):
        gradw1, gradw2, gradb = compute_gradient(x1, x2, y, w1, w2, b)
        b -= learning_rate * gradb
        w1 -= learning_rate * gradw1
        w2 -= learning_rate * gradw2
        loss = loss_function(x1, x2, w1, w2, y, b)
        if i % 1000 == 0:  # In loss mỗi 1000 vòng để kiểm tra
            print(f"Step {i}: loss = {loss}")
        if loss < 1e-6:
            break
    return w1, w2, b


# --- Đọc dữ liệu ---
df = pd.read_csv(r"C:\python\gradient descent\house_price_data.csv")

# Chuyển thành list
x1 = df['area'].tolist()
x2 = df['bedrooms'].tolist()
y = df['price'].tolist()

# --- Scale dữ liệu ---
x1_scaled = [xi / max(x1) for xi in x1]
x2_scaled = [xi / max(x2) for xi in x2]
y_scaled = [yi / max(y) for yi in y]

# --- Khởi tạo ---
w1_init = 0
w2_init = 0
b_init = 0
loop = 10000
learning_rate = 0.01  # giảm để hội tụ tốt hơn

# --- Huấn luyện ---
w1, w2, b = gradient_descent(x1_scaled, x2_scaled, y_scaled,
                             w1_init, w2_init, b_init,
                             learning_rate, loop)

# --- Khôi phục hệ số thực ---
w1_real = w1 * max(y) / max(x1)
w2_real = w2 * max(y) / max(x2)
b_real = b * max(y)

print("Kết quả:")
print(f"w1 = {w1_real}, w2 = {w2_real}, b = {b_real}")


X = np.column_stack((x1, x2))  # ghép 2 cột thành ma trận n x 2
y_arr = np.array(y)

# Huấn luyện mô hình LinearRegression
model = LinearRegression()
model.fit(X, y_arr)

# In ra kết quả để so sánh
print("\n--- Kết quả kiểm tra bằng sklearn ---")
print(f"w1_sklearn = {model.coef_[0]}")   # hệ số của x1
print(f"w2_sklearn = {model.coef_[1]}")   # hệ số của x2
print(f"b_sklearn  = {model.intercept_}") # hệ số b

# --- Vẽ đồ thị 3D ---
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

# Vẽ các điểm dữ liệu gốc
ax.scatter(x1, x2, y, color='blue', label='Data')

# Tạo mặt phẳng hồi quy từ mô hình tự xây dựng
x1_range = np.linspace(min(x1), max(x1), 10)
x2_range = np.linspace(min(x2), max(x2), 10)
x1_grid, x2_grid = np.meshgrid(x1_range, x2_range)
y_pred_surface = w1_real * x1_grid + w2_real * x2_grid + b_real

# Vẽ mặt phẳng hồi quy
ax.plot_surface(x1_grid, x2_grid, y_pred_surface, alpha=0.5, color='red', label='Regression Plane')
# matplotlib không hỗ trợ label cho surface trực tiếp nên dùng legend thủ công

# Gán nhãn và tiêu đề
ax.set_xlabel('Area')
ax.set_ylabel('Bedrooms')
ax.set_zlabel('Price')
ax.set_title('Hồi quy tuyến tính bằng Gradient Descent')

# Hiển thị chú thích thủ công
red_patch = plt.Line2D([0], [0], marker='s', color='w', label='Regression Plane',
                       markerfacecolor='red', markersize=10, alpha=0.5)
blue_patch = plt.Line2D([0], [0], marker='o', color='w', label='Data',
                        markerfacecolor='blue', markersize=8)
ax.legend(handles=[blue_patch, red_patch])

plt.tight_layout()
plt.show()



