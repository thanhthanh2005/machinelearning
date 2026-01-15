import tensorflow as tf
from tensorflow import keras
import random, math, time

# --- Load dữ liệu MNIST ---
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = x_train.reshape(60000, 784) / 255.0
x_test  = x_test.reshape(10000, 784) / 255.0

y_train = keras.utils.to_categorical(y_train, 10)
y_test  = keras.utils.to_categorical(y_test, 10)


def dot(W, x):
    return [sum(W[i][j] * x[j] for j in range(len(x))) for i in range(len(W))]

def relu(z):
    return [max(0, i) for i in z]

def relu_derivative(z):
    return 1 if z > 0 else 0

def softmax(x):
    e = [math.exp(i - max(x)) for i in x]  #tránh tràn số
    s = sum(e)
    return [i / s for i in e]

def add(a, b):
    return [a[i] + b[i] for i in range(len(a))]

def init_random(rows, cols):
    W = [[random.uniform(-0.1, 0.1) for _ in range(cols)] for _ in range(rows)]
    b = [0.0 for _ in range(rows)]
    return W, b

class ANN:
    def __init__(self, input_size, hidden1_size, hidden2_size, output_size, lr=0.01):
        self.input_size = input_size
        self.hidden1_size = hidden1_size
        self.hidden2_size = hidden2_size
        self.output_size = output_size
        self.lr = lr

        self.W1, self.b1 = init_random(hidden1_size, input_size)
        self.W2, self.b2 = init_random(hidden2_size, hidden1_size)
        self.W3, self.b3 = init_random(output_size, hidden2_size)

    def forward(self, x):
        self.z1 = add(dot(self.W1, x), self.b1)
        self.a1 = relu(self.z1)

        self.z2 = add(dot(self.W2, self.a1), self.b2)
        self.a2 = relu(self.z2)

        self.z3 = add(dot(self.W3, self.a2), self.b3)
        self.y_hat = softmax(self.z3)
        return self.y_hat

    def compute_loss(self, y_hat, y):
        return -sum(y[i] * math.log(y_hat[i] + 1e-9) for i in range(len(y)))

    def backward(self, x, y):
        dz3 = [self.y_hat[i] - y[i] for i in range(self.output_size)]
        dW3 = [[dz3[i] * self.a2[j] for j in range(self.hidden2_size)] for i in range(self.output_size)]
        db3 = dz3[:]

        dA2 = []
        for i in range(self.hidden2_size):
            tmp = 0
            for j in range(self.output_size):
                tmp += dz3[j] * self.W3[j][i]
            dA2.append(tmp)
        dZ2 = [dA2[i] * relu_derivative(self.z2[i]) for i in range(self.hidden2_size)]
        dW2 = [[dZ2[i] * self.a1[j] for j in range(self.hidden1_size)] for i in range(self.hidden2_size)]
        db2 = dZ2[:]

        dA1 = []
        for i in range(self.hidden1_size):
            tmp = 0
            for j in range(self.hidden2_size):
                tmp += self.W2[j][i] * dZ2[j]
            dA1.append(tmp)        
        dZ1 = [dA1[i] * relu_derivative(self.z1[i]) for i in range(self.hidden1_size)]
        dW1 = [[dZ1[i] * x[j] for j in range(self.input_size)] for i in range(self.hidden1_size)]
        db1 = dZ1[:]

        for i in range(self.output_size):
            for j in range(self.hidden2_size):
                self.W3[i][j] -= self.lr * dW3[i][j]
            self.b3[i] -= self.lr * db3[i]

        for i in range(self.hidden2_size):
            for j in range(self.hidden1_size):
                self.W2[i][j] -= self.lr * dW2[i][j]
            self.b2[i] -= self.lr * db2[i]

        for i in range(self.hidden1_size):
            for j in range(self.input_size):
                self.W1[i][j] -= self.lr * dW1[i][j]
            self.b1[i] -= self.lr * db1[i]

    def train_sample(self, x, y):
        y_hat = self.forward(x)
        loss = self.compute_loss(y_hat, y)
        self.backward(x, y)
        return loss

    def accuracy(self, X, Y):
        correct = 0
        for i in range(len(X)):
            y_hat = self.forward(X[i])
            if y_hat.index(max(y_hat)) == Y[i].index(max(Y[i])):
                correct += 1
        return correct / len(X)


    def train(self, X, Y, epochs):
        for epoch in range(epochs):
            indices = list(range(len(X)))
            random.shuffle(indices)
            total_loss = 0
            for i in indices:
                total_loss += self.train_sample(X[i], Y[i])
            acc = self.accuracy(X, Y) 
            print(f"Epoch {epoch + 1}: loss = {total_loss / len(X):.4f}, acc = {acc * 100}%")

mlp = ANN(784, 128, 64, 10, lr = 0.01)

print("Bắt đầu huấn luyện...")
mlp.train(x_train.tolist(), y_train.tolist(), epochs = 5)

acc_test = mlp.accuracy(x_test.tolist(), y_test.tolist())
print(f"🎯 Độ chính xác trên test: {acc_test * 100:.2f}%")


