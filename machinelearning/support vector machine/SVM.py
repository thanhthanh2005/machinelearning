import numpy as np
from sklearn import datasets
import matplotlib.pyplot as plt


iris = datasets.load_iris()
X = iris.data[:100, :2] 
y = iris.target[:100]
y = np.where(y == 0, -1, 1)  

class LinearSVM:
    def __init__(self, lr = 0.001, lamda = 0.01, loop = 1000):
        self.lr = lr
        self.lamda = lamda
        self.loop = loop
        self.w = None
        self.b = None

    def fit(self, X, y):
        n_features = X.shape[1]
        self.w = np.zeros(n_features)
        self.b = 0

        for _ in range(self.loop):
            for idx, x_i in enumerate(X):
                condition = y[idx] * (np.dot(x_i, self.w) + self.b) >= 1
                if condition:
                    self.w -= self.lr * (2 * self.lamda * self.w)
                else:
                    self.w -= self.lr * (2 * self.lamda * self.w - np.dot(x_i, y[idx]))
                    self.b -= self.lr * (-y[idx])

    def predict(self, X):
        test = np.dot(X, self.w) + self.b
        return np.sign(test)

svm = LinearSVM(lr = 0.001, lamda = 0.01, loop = 1000)
svm.fit(X, y)

def plot_svm(X, y, model):
    plt.scatter(X[:, 0], X[:, 1], c = y, cmap = 'bwr', s = 50)
    
    x1 = np.linspace(X[:,0].min()-1, X[:,0].max() + 1, 50)
    x2 = -(model.w[0] * x1 + model.b) / model.w[1]
    plt.plot(x1, x2, 'k-')

    plt.xlabel('Sepal length')
    plt.ylabel('Sepal width')
    plt.title('SVM with Hinge Loss (from scratch)')
    plt.show()

plot_svm(X, y, svm)
