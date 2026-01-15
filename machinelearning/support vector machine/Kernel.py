import numpy as np
import matplotlib.pyplot as plt

def linear_kernel(x1, x2):
    return np.dot(x1, x2)

def polynomial_kernel(x1, x2, p = 2):
    return (1 + np.dot(x1, x2)) ** p

def rbf_kernel(x1, x2, gamma = 10):
    dist = np.linalg.norm(x1 - x2) ** 2
    return np.exp(-gamma * dist)

class CustomSVM:
    def __init__(self, kernel = polynomial_kernel, C = 1.0, lr = 0.001, epochs = 1000):
        self.kernel = kernel
        self.C = C              
        self.lr = lr            
        self.epochs = epochs
        self.alpha = None       
        self.b = 0              
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
        n_samples = X.shape
        
        self.alpha = np.zeros(n_samples)
        
        self.K = np.zeros((n_samples, n_samples))
        for i in range(n_samples):
            for j in range(n_samples):
                self.K[i, j] = self.kernel(X[i], X[j])
        
        for _ in range(self.epochs):
            gradient = 1 - y * (np.dot(self.K, self.alpha * y))
            self.alpha += self.lr * gradient
            
        idx = np.where((self.alpha > 0) & (self.alpha < self.C))[0]
        if len(idx) > 0:
            i = idx[0]
            prediction_sum = np.sum(self.alpha * self.y_train * self.K[:, i])
            self.b = self.y_train[i] - prediction_sum
        else:
            self.b = 0 

    def predict(self, X_new):
        y_pred = []
        for x in X_new:
            prediction = 0
            for i in range(len(self.alpha)):
                if self.alpha[i] > 0:
                    prediction += self.alpha[i] * self.y_train[i] * self.kernel(self.X_train[i], x)
            
            prediction += self.b
            y_pred.append(np.sign(prediction))
        return np.array(y_pred)
    
def create_circle_data(n = 100):
    np.random.seed(42)
    X = []
    y = []
    for _ in range(n):
        x1 = np.random.uniform(-1.5, 1.5)
        x2 = np.random.uniform(-1.5, 1.5)
        
        if x1 ** 2 + x2 ** 2 < 0.6: 
            label = 1
        elif x1 ** 2 + x2 ** 2 > 0.8: 
            label = -1
        else:
            continue 
            
        X.append([x1, x2])
        y.append(label)
    return np.array(X), np.array(y)

X, y = create_circle_data(200)

svm = CustomSVM(kernel = rbf_kernel, C = 10.0, epochs = 1000, lr = 0.001)
svm.fit(X, y)


xx, yy = np.meshgrid(np.linspace(-1.5, 1.5, 50), np.linspace(-1.5, 1.5, 50))
X_grid = np.c_[xx.ravel(), yy.ravel()]
Z = svm.predict(X_grid)
Z = Z.reshape(xx.shape)

plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, Z, alpha = 0.3, cmap = 'coolwarm')
plt.scatter(X[:, 0], X[:, 1], c = y, cmap = 'coolwarm', edgecolors = 'k')
plt.title("SVM from Scratch (RBF Kernel) - Phân loại dữ liệu tròn")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()