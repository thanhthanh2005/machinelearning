import pandas as pd

# Đọc dữ liệu từ file CSV
df = pd.read_csv("Sal.csv")  # thay "ten_file.csv" bằng tên file của bạn

from sklearn.linear_model import LinearRegression

# Tách đầu vào và đầu ra
X = df[['age', 'experience']]  # các biến đầu vào
y = df['income']               # biến mục tiêu

# Tạo và huấn luyện mô hình
model = LinearRegression()
model.fit(X, y)

# In hệ số
print("Intercept (θ0):", model.intercept_)
print("Coefficients (θ1 - age, θ2 - experience):", model.coef_)
