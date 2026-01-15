# Dữ liệu đầu vào
# x_in = [[13, 8], [14, 4], [26, 7], [23, 12]]  # 4 mẫu, 2 đặc trưng
# y_in = [205, 200, 214, 197]

x_in = [
    [25, 1], [30, 3], [47, 2], [32, 5], [43, 10], 
    [51, 7], [28, 5], [33, 4], [37, 5], [39, 8],
    [29, 1], [47, 9], [54, 5], [51, 4], [44, 12], 
    [41, 6], [58, 17], [23, 1], [44, 9], [37, 10]
]  # 20 mẫu, 2 đặc trưng

y_in = [
    30.450, 35.670, 31.580, 40.130, 47.830, 41.630, 41.340, 37.650, 40.250, 45.150,
    27.840, 46.110, 36.720, 34.800, 51.300, 38.900, 63.600, 30.870, 44.190, 48.700
]
#x_in = [[147], [150], [153], [158], [163], [165], [168], [170], [173], [175], [178], [180], [183]]
#y_in = [ 49, 50, 51,  54, 58, 59, 60, 62, 63, 64, 66, 67, 68]
m = len(x_in)  # số mẫu
n = len(x_in[0])  # số đặc trưng

# Hàm max theo cột
def max_per_column(data):
    return [max([row[i] for row in data]) for i in range(len(data[0]))]

# Chuẩn hóa x và y
x_max = max_per_column(x_in)
x = [[x_in[i][j] / x_max[j] for j in range(n)] for i in range(m)]
y_max = max(y_in)
y = [val / y_max for val in y_in]

# Khởi tạo tham số
w = [0.0 for _ in range(n)]
b = 0.0
alpha = 0.1
loop = 40000

# Gradient Descent
for l in range(loop + 1):
    # Tính loss J mỗi 1000 vòng lặp
    if l % 1000 == 0:
        J = 0.0
        for i in range(m):
            f=0
            for j in range(n):
                f+=w[j] * x[i][j]
            f+=b
            J += (f - y[i]) ** 2
        J *= 1 / (2 * m)
        print(f"Lần lặp thứ {l} J = {J}")

    # Cập nhật w
    temp_w = [0.0] * n
    for k in range(n):
        dJ_w = 0.0
        for i in range(m):
            f=0
            for j in range(n):
                f+=w[j] * x[i][j]
            f+=b
            dJ_w += (f - y[i]) * x[i][k]
        temp_w[k] = w[k] - alpha * dJ_w / m
    # Cập nhật b
    dJ_b = 0.0
    for i in range(m):
        f=0
        for j in range(n):
            f+=w[j] * x[i][j]
        f+=b
        dJ_w += (f - y[i])
        temp_b = b - alpha * dJ_w / m
    w = temp_w
    b = temp_b

# Quy chuẩn lại w và b
w_scaled = [(w[i] * y_max) / x_max[i] for i in range(n)]
b_scaled = b * y_max

print("w =", w_scaled)
print("b =", b_scaled)