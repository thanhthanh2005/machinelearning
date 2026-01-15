import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
from sklearn.model_selection import KFold

def sigmoid(z): 
    return 1 / (1 + np.exp(-z))

def feature_mapping(input):
    X_spec = []
    for i in range(len(input)):
        x1 = input[i][0]
        x2 = input[i][1]
        tmp = [x1, x2, x1 ** 2, x2 ** 2, x1 * x2, 
               (x1 ** 2) * x2, x1 * (x2 ** 2), x1 ** 3, x2 ** 3,
               (x1 ** 3) * x2, x1 * (x2 ** 3), x1 ** 4, x2 ** 4]
        X_spec.append(tmp)
    return X_spec

def scale_data(X):
    n = len(X)
    m = len(X[0])
    X_scaled = [[0.0] * m for _ in range(n)]
    for j in range(m): 
        cols = [X[i][j] for i in range(n)]
        min_val = min(cols)
        max_val = max(cols)
        for i in range(n):
            X_scaled[i][j] = (X[i][j] - min_val) / (max_val - min_val) if max_val != min_val else 0.0
    return X_scaled
            
def lgt_regression(X, y, w, b, ln_rate, epochs, lamda):
    n = len(X)
    m = len(X[0])
    
    for epoch in range(epochs):
        dw = [0.0] * m
        db = 0.0
        loss = 0.0
        for i in range(n):
            z = sum(w[j] * X[i][j] for j in range(m)) + b
            y_pred = sigmoid(z)
            error = y_pred - y[i]
            
            for j in range(m):
                dw[j] += error * X[i][j]
            db += error
            loss += -(y[i] * math.log(y_pred + 1e-9) + (1 - y[i]) * math.log(1 - y_pred + 1e-9))
        for j in range(m):
            w[j] -= ln_rate * ((dw[j] / n) + (lamda / n) * w[j])
        b -= ln_rate * db / n
        if epoch % 1000 == 0:
            print(f"Epoch {epoch}, Loss = {loss / n}")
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

def fold_split_index(X, k_folds, seed = 42):
    n = len(X)
    indices = list(range(n))
    random.seed(seed)
    random.shuffle(indices)
    
    fold_size = n // k_folds
    folds = []
    
    for i in range(k_folds):
        start = i * fold_size
        end = (i + 1) * fold_size if i < k_folds - 1 else n
        test_index = indices[start:end]
        train_index = []
        for j in range(n):
            if j not in test_index: train_index.append(j)
        folds.append((train_index, test_index))
    return folds

df = pd.read_csv(r'D:\python\machinelearning\logistic_regression\dataset1.csv')
df.columns = ['x1', 'x2', 'label']
X = df[['x1', 'x2']].values
y = df['label'].values

X_fm = feature_mapping(X)

combined = list(zip(X_fm, y))
random.shuffle(combined)
X_fm, y = zip(*combined)
X_fm = list(X_fm)
y = list(y)  


# Parameters
nums_features = len(X_fm[0])
w_init = [0.0] * nums_features
b_init = 0.0
epochs = 10000
learning_rate = 0.1
lamda = 0.01
k_folds = 5

# K-fold cross-validation
folds = fold_split_index(X_fm, 5, seed = 42)
accuracies = []

for i in range(len(folds)):
    print("Folds: ", i)
    train_index, test_index = folds[i]
    
    trainX = [X_fm[i] for i in train_index]
    trainY = [y[i] for i in train_index]
    testX = [X_fm[i] for i in test_index]
    testY = [y[i] for i in test_index]
    
    w = w_init[:]
    b = b_init
    
    w, b = lgt_regression(trainX, trainY, w, b, learning_rate,
                          epochs, lamda)
    
    accuracy = check(testX, testY, w, b)
    accuracies.append(accuracy)
    
    
    print(accuracy)
    
avg_accuracy = sum(accuracies) / len(accuracies)
print(avg_accuracy)

    