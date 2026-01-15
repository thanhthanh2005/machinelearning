import numpy as np
import matplotlib.pyplot as plt

x = np.array([147, 150, 153, 158, 163, 165, 168, 170, 173, 175, 178, 180, 183])
y = np.array([49, 50, 51, 54, 58, 59, 60, 62, 63, 64, 66, 67, 68])

x_line = np.linspace(140, 190, 100)
y1 = 0.559 * x_line - 33.73
y2 = 0.23 * x_line + 20.19
y3 = 1.5049 * x_line - 0.496

plt.scatter(x, y, color='red', label='Dữ liệu')
plt.plot(x_line, y1, color='blue', label='y = 0.559x - 33.73')
#plt.plot(x_line, y2, color='orange', label='y = 0.23x + 20.19')
plt.plot(x_line, y3, color='red', label='y = 1.5049x - 0.496')
plt.axis([140, 190, 45, 75])
plt.xlabel('Height (cm)')
plt.ylabel('Weight (kg)')
plt.legend()
plt.grid(True)
plt.show()