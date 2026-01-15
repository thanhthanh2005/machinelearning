import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from sklearn import datasets

# 1. Tạo dữ liệu mẫu: 2 vòng tròn lồng nhau (như ví dụ trước)
X, _ = datasets.make_circles(n_samples=1000, factor=0.5, noise=0.05)

# 2. Chọn min_pts (k)
k = 4 # Thường chọn k = min_pts

# 3. Tính khoảng cách đến hàng xóm thứ k
# Chúng ta dùng NearestNeighbors để tìm k điểm gần nhất cho mỗi điểm
nbrs = NearestNeighbors(n_neighbors=k).fit(X)
distances, indices = nbrs.kneighbors(X)

# distances là mảng (N, k). Cột cuối cùng (cột k-1) là khoảng cách tới hàng xóm thứ k
k_distances = distances[:, k-1]

# 4. Sắp xếp khoảng cách từ bé đến lớn
k_distances = np.sort(k_distances)

# 5. Vẽ đồ thị k-distance để tìm Elbow
plt.figure(figsize=(8, 4))
plt.plot(k_distances)
plt.title("Đồ thị K-Distance (Tìm Epsilon)")
plt.ylabel(f"Khoảng cách đến hàng xóm thứ {k}")
plt.xlabel("Các điểm dữ liệu (đã sắp xếp)")
plt.grid(True)
plt.show()