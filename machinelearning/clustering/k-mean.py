import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
import random

iris = datasets.load_iris()
X = iris.data[:, :2]
y_true = iris.target

class KMean:
    def __init__(self, k = 3, loop = 100, epsilon = 0.0001):
        self.k = k
        self.loop = loop
        self.epsilon = epsilon
        self.label = None
        self.centroids = None
    
    def distance(self, a, b):
        return np.sqrt(np.sum((a - b) ** 2))
    
    def fit(self, data):
        indices = list(range(data.shape[0]))
        random.shuffle(indices)
        random_indices = np.array(indices[:self.k])
        self.centroids = data[random_indices]
        
        for _ in range(self.loop):
            clusters = [[] for _ in range(self.k)]
            labels = []
            
            for point in data:
                point_distance = [self.distance(point, ctr) for ctr in self.centroids]
                closest_idx = np.argmin(point_distance)
                clusters[closest_idx].append(point)
                labels.append(closest_idx)
                
            prev_centr = self.centroids.copy()
                
            for idx in range(self.k):
                if clusters[idx]:
                    self.centroids[idx] = np.mean(clusters[idx], axis = 0)
                    
            shift_test = np.sum(self.distance(prev_centr[i], self.centroids[i]) for i in range(self.k))
            if shift_test < self.epsilon: 
                break
            
            self.label = np.array(labels)

model = KMean()
model.fit(X)

plt.figure(figsize = (12, 5))

plt.subplot(1, 2, 1)
plt.scatter(X[:, 0], X[:, 1], c = 'gray', s = 30)
plt.title("Dữ liệu gốc (Iris - 2 features)")
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")


plt.subplot(1, 2, 2)

plt.scatter(X[:, 0], X[:, 1], c = model.label, cmap = 'viridis', s = 30)

plt.scatter(model.centroids[:, 0], model.centroids[:, 1], c = 'red', marker = 'x', s = 200, label = 'Centroids')
plt.title("Kết quả K-means (K=3)")
plt.xlabel("Sepal Length")
plt.legend()

plt.tight_layout()
plt.show()
            
        