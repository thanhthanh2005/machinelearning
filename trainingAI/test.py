import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

# Dữ liệu (x1, x2: input; y: output)
data = [
    [25, 1, 30.450], [30, 3, 35.670], [47, 2, 31.580], [32, 5, 40.130], [43, 10, 47.830],
    [51, 7, 41.630], [28, 5, 41.340], [33, 4, 37.650], [37, 5, 40.250], [39, 8, 45.150],
    [29, 1, 27.840], [47, 9, 46.110], [54, 5, 36.720], [51, 4, 34.800], [44, 12, 51.300],
    [41, 6, 38.900], [58, 17, 63.600], [23, 1, 30.870], [44, 9, 44.190], [37, 10, 48.700]
]
df = pd.DataFrame(data, columns=['x1', 'x2', 'y'])

# Huấn luyện mô hình hồi quy
X = df[['x1', 'x2']]
y = df['y']
model = LinearRegression().fit(X, y)

# Tạo lưới dữ liệu cho mặt phẳng
x1_range = np.linspace(df['x1'].min(), df['x1'].max(), 20)
x2_range = np.linspace(df['x2'].min(), df['x2'].max(), 20)
x1_grid, x2_grid = np.meshgrid(x1_range, x2_range)

# Dự đoán y cho lưới bằng DataFrame để tránh cảnh báo
grid_input = pd.DataFrame(np.c_[x1_grid.ravel(), x2_grid.ravel()], columns=['x1', 'x2'])
y_grid = model.predict(grid_input).reshape(x1_grid.shape)

# Vẽ đồ thị bằng Plotly
fig = go.Figure()

# Các điểm dữ liệu thực
fig.add_trace(go.Scatter3d(
    x=df['x1'], y=df['x2'], z=df['y'],
    mode='markers',
    marker=dict(size=5, color='red'),
    name='Dữ liệu thực'
))

# Mặt phẳng hồi quy
fig.add_trace(go.Surface(
    x=x1_grid, y=x2_grid, z=y_grid,
    opacity=0.5,
    colorscale='Viridis',
    name='Mặt phẳng hồi quy'
))

fig.update_layout(
    title='Mô phỏng dữ liệu và mặt phẳng hồi quy tuyến tính',
    scene=dict(
        xaxis_title='x1 (input)',
        yaxis_title='x2 (input)',
        zaxis_title='y (output)'
    )
)

fig.show()
