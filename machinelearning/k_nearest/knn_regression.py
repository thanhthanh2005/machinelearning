from sklearn.datasets import load_iris
import random
import math

iris = load_iris()
X = iris.data[:, :3]   # 3 feature đầu
y = iris.data[:, 3] 

def scale_data(X, y):
    n = len(X)
    m = len(X[0])
    X_scaled = [[0.0] * m for _ in range(n)]
    y_scaled = [0.0] * n
    for j in range(m): 
        cols = []
        for i in range(n): cols.append(X[i][j])
        min_val = min(cols)
        max_val = max(cols)
        for i in range(n):
            X_scaled[i][j] = (X[i][j] - min_val) / (max_val - min_val)
            
    for i in range(n):
        y_scaled[i] = (y[i] - min(y)) / (max(y) - min(y))
        
    return X_scaled, y_scaled
    

def distance(x1, x2):
    d = 0
    for i in range(len(x1)):
        d += (x1[i] - x2[i]) ** 2
    return math.sqrt(d)
def knn_regression(X, y, test_point, k):
    dist = []
    for i in range(len(X)):
        d = distance(X[i], test_point)
        dist.append((d, y[i]))
    
    for i in range(len(dist) - 1):
        for j in range(i + 1, len(dist)):
            if dist[i][0] > dist[j][0]:
                dist[i], dist[j] = dist[j], dist[i]
                
    total = 0
    for i in range(k): total += dist[i][1]
    return total / k

def check(train_X, train_y, test_X, test_y, k):
    mse = 0
    for i in range(len(test_X)):
        pred = knn_regression(train_X, train_y, test_X[i], k)
        mse += (pred - test_y[i]) ** 2
    return (mse / len(test_X)) ** 0.5
        
X_new, y_new = scale_data(X, y)

#Chia dữ liệu
combined = list(zip(X_new, y_new))
random.shuffle(combined)
split_ratio = 0.8
split_index = int(len(combined) * split_ratio)
train_data = combined[:split_index]
test_data  = combined[split_index:]
train_X, train_y = zip(*train_data)
test_X, test_y   = zip(*test_data)
    
print(check(train_X, train_y, test_X, test_y, 5))

