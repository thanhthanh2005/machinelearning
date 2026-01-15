from sklearn.datasets import load_iris
import math
import random

iris = load_iris()
X = iris.data
y = iris.target

def distance(x1, x2):
    d = 0
    for i in range(len(x1)):
        d += (x1[i] - x2[i]) ** 2
    return math.sqrt(d)

def max_labels(arr):
    freq = [0] * (int(max(arr)) + 1)
    for num in arr:
        freq[num] += 1
    max_count = 0
    max_id = 0
    for i in range(len(freq)):
        if freq[i] > max_count:
            max_count = freq[i]
            max_id = i
    return max_id


def knn_algorithms(X, y, test_point, k):
    dist = []
    for i in range(len(X)):
        d = distance(X[i], test_point)
        dist.append((d, y[i]))
    
    for i in range(len(dist) - 1):
        for j in range(i + 1, len(dist)):
            if dist[i][0] > dist[j][0]:
                dist[i], dist[j] = dist[j], dist[i]
    neighbors = []
    for i in range(k):
        neighbors.append(dist[i][1])
    return max_labels(neighbors)

def check(train_X, train_y, test_X, test_y, k):
    correct = 0
    for i in range(len(test_X)):
        pred = knn_algorithms(train_X, train_y, test_X[i], k)
        if pred == test_y[i]:
            correct += 1
    return correct / len(test_X)

#Chia dữ liệu
combined = list(zip(X, y))
random.shuffle(combined)
split_ratio = 0.7
split_index = int(len(combined) * split_ratio)
train_data = combined[:split_index]
test_data  = combined[split_index:]
train_X, train_y = zip(*train_data)
test_X, test_y   = zip(*test_data)
    
print(check(train_X, train_y, test_X, test_y, 5))
        
    
    


    
