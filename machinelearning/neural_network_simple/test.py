from tensorflow import keras
import numpy as np
import random, math, time

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = x_train.reshape(60000, 784) / 255.0
x_test = x_test.reshape(10000, 784) / 255.0

def one_hot_coding(labels, num_classes):
    result = []
    for label in labels:
        vect = [0] * num_classes
        vect[label] = 1
        result.append(vect)
    return result
        
def relu(z):
    return [max(0, i) for i in z]

def relu_derivative(z):
    return (z > 0) * 1.0

def softmax(x):
    e = [math.exp(i - max(x)) for i in x]
    s = sum(e)
    return [i / s for i in e]

def init_random(rows, cols):
    W = [[random.uniform(-0.1, 0.1) for _ in range(cols)] for _ in range(rows)]
    b = [0 for _ in range(rows)]
    return W, b

y_train = one_hot_coding(y_train, 10)
y_test = one_hot_coding(y_test, 10)

class ANN:
    def __init__(self, input_size, hidden1_size, hidden2_size, output_size, lr):
        self.input_size = input_size
        self.hidden1_size = hidden1_size
        self.hidden2_size = hidden2_size
        self.output_size = output_size
        self.lr = lr
        
        self.W1, self.b1 = init_random(hidden1_size, input_size)
        self.W2, self.b2 = init_random(hidden2_size, hidden1_size)
        self.W3, self.b3 = init_random(output_size, hidden2_size)
        
    def feedforward(self, x):
        self.z1 = self.W1 @ x + self.b1
        self.a1 = relu(self.z1)
        
        self.z2 = self.W2 @ self.a1 + self.b2
        self.a2 = relu(self.z2)
        
        self.z3 = self.W3 @ self.a2 + self.b3
        self.y_pred = softmax(self.z3)
        return self.y_pred
    
    def compute_loss(self, y_pred, y):
        return -np.sum(y * np.log(y_pred + 1e-9))
    
    def backpropagation(self, x, y):
        dz3 = self.y_pred - y
        dW3 = dz3 @ self.a2.T
        db3 = dz3[:]
        
        da2 = self.W3.T @ dz3
        dz2 = da2 * relu_derivative(self.z2)
        dW2 = dz2 @ self.a1.T
        db2 = dz2[:]
        
        da1 = self.W2.T @ dz2
        dz1 = da1 * relu_derivative(self.z1)
        dW1 = dz1 @ x.T
        db1 = dz1[:]
        
        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * db3
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        
    def train_sample(self, x, y):
        y_pred = self.feedforward(x)
        loss = self.compute_loss(y_pred, y)
        self.backpropagation(x, y)
        return loss
    
    def accuracy(self, X, Y):
        correct = 0
        for i in range(len(X)):
            y_hat = self.forward(X[i].reshape(-1, 1))
            if np.argmax(y_hat) == np.argmax(Y[i]):
                correct += 1
        return correct / len(X)
    
    def train(self, X, Y, epochs):
        for epoch in range(epochs):
            indices = np.arange(len(X))
            np.random.shuffle(indices)
            total_loss = 0
            for i in indices:
                x = X[i].reshape(-1, 1)
                y = Y[i].reshape(-1, 1)
                total_loss += self.train_sample(x, y)
            acc = self.accuracy(X[:1000], Y[:1000])
            print(f"Epoch {epoch+1}: loss={total_loss/len(X):.4f}, acc(1000 mẫu)={acc*100:.2f}%")

ann = ANN(784, 128, 64, 10, lr = 0.01)
print("Bắt đầu huấn luyện...")
start = time.time()
ann.train(x_train, y_train, epochs=5)
end = time.time()

acc_test = ann.accuracy(x_test, y_test)
print(f"🎯 Độ chính xác trên test: {acc_test * 100:.2f}%")
print(f"⏱️ Thời gian train: {end-start:.2f} giây")
        
        
        
        



