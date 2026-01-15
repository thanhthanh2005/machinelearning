import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Giả sử dữ liệu trong DataFrame df
df = pd.read_csv("Salary.csv")  # hoặc tạo DataFrame từ list nếu bạn nhập tay

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

def income(age, experience):
    return 31261.69 - 99.20 * age + 2162.40 * experience

# Tạo dữ liệu cho mặt phẳng
age_range = np.linspace(20, 60, 50)  # Phạm vi tuổi từ 20 đến 60
experience_range = np.linspace(0, 20, 50)  # Phạm vi kinh nghiệm từ 0 đến 20
age_grid, experience_grid = np.meshgrid(age_range, experience_range)
income_grid = income(age_grid, experience_grid)

# Vẽ đồ thị 3D
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Vẽ mặt phẳng
ax.plot_surface(age_grid, experience_grid, income_grid, alpha=0.5, cmap='viridis')

ax.scatter(df['age'], df['experience'], df['income'], c='blue', marker='o')
ax.set_xlabel('Age')
ax.set_ylabel('Experience')
ax.set_zlabel('Income')
ax.set_title('3D Scatter Plot of Income vs Age & Experience')

plt.show()
