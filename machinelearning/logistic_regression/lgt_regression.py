import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random


def sigmoid(z): 
    return 1 / (1 + np.exp(-z))

def feature_mapping(input):
    X_spec = []
    for i in range(len(input)):
        x1 = input[i][0]
        x2 = input[i][1]
        tmp = [x1, x2, x1 ** 2, x2 ** 2, x1 * x2]
        X_spec.append(tmp)
    return X_spec

def scale_data(X):
    n = len(X)
    m = len(X[0])
    X_scaled = [[0.0] * m for _ in range(n)]
    for j in range(m): 
        cols = []
        for i in range(n): cols.append(X[i][j])
        min_val = min(cols)
        max_val = max(cols)
        for i in range(n):
            X_scaled[i][j] = (X[i][j] - min_val) / (max_val - min_val)
    return X_scaled
            
def lgt_regression(X, y, w, b, ln_rate, epochs):
    n = len(X)
    m = len(X[0])
    
    for epoch in range(epochs):
        dw = [0.0] * m
        db = 0.0
        loss = 0.0
        for i in range(n):
            z = 0
            for j in range(m): z += w[j] * X[i][j]
            z += b
            
            y_pred = sigmoid(z)
            error = y_pred - y[i]
            
            for j in range(m):
                dw[j] += error * X[i][j]
            db += error
            loss += -(y[i] * math.log(y_pred + 1e-9) + (1 - y[i]) * math.log(1 - y_pred + 1e-9))
        for j in range(m):
            w[j] -= ln_rate * dw[j] / n
        b -= ln_rate * db / n
        if epoch % 1000 == 0:
            print("Loss = ", loss / n)
    return w, b

def check(X, y, w, b):
    n = len(X)
    m = len(X[0])
    
    correct = 0
    for i in range(n):
        z = sum(w[j] * X[i][j] for j in range(m)) + b
        y_pred = sigmoid(z)
        pred_label = 1 if y_pred >= 0.5 else 0
        if pred_label == y[i]:
            correct += 1
    return correct / n
                
df = pd.read_csv(r'D:\python\machinelearning\logistic_regression\dataset2.csv')
df.columns = ['x1', 'x2', 'label']
X = df[['x1', 'x2']].values
y = df['label'].values

X_fm = scale_data(X)


combined = list(zip(X_fm, y))
random.shuffle(combined)
X_fm, y = zip(*combined)
X_fm = list(X_fm)
y = list(y)

train_ratio = 0.7
split_index = int(train_ratio * len(X_fm))
X_train = X_fm[:split_index]
y_train = y[:split_index]
X_test = X_fm[split_index:]
y_test = y[split_index:]


nums_samples = len(X_train)
nums_features = len(X_fm[0])

w_init = [0.0] * nums_features
b_init = 0.0
epochs = 10000
learning_rate = 0.1

w, b = lgt_regression(X_train, y_train, w_init, b_init, learning_rate, epochs)
    
for i in range(nums_features): print(w[i])
print(b)

print("Accuracy:", check(X_test, y_test, w, b))



# Vẽ đồ thị

X_scaled = scale_data(X)
y = list(df['label'])

w1 = w[0]
w2 = w[1]

for i in range(len(X_scaled)):
    if y[i] == 1:
        plt.scatter(X_scaled[i][0], X_scaled[i][1], color='blue', marker='o')
    else:
        plt.scatter(X_scaled[i][0], X_scaled[i][1], color='red', marker='x')

x_values = [min([x[0] for x in X_scaled]), max([x[0] for x in X_scaled])]
y_values = [-(w1 * x + b) / w2 for x in x_values]

plt.plot(x_values, y_values, color = 'green', label = 'Decision boundary')

plt.xlabel('x1 (scaled)')
plt.ylabel('x2 (scaled)')
plt.legend()
plt.title('Scaled Data with Decision Boundary')
plt.show()




    