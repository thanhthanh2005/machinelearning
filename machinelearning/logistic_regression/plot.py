import math
import pandas as pd
import numpy as np

df = pd.read_csv(r'D:\python\machinelearning\logistic_regression\microchips-dataset.csv')

df.columns = ['x1', 'x2', 'label']

X = df[['x1', 'x2']].values
y = df['label'].values

def sigmoid(z): 
    return 1 / (1 + np.exp(-z))

def feature_mapping(input):
    X_spec = []
    for i in range(len(input)):
        x1 = input[i][0]
        x2 = input[i][1]
        tmp = [x1, x2]
        X_spec.append(tmp)
    return X_spec

X_fm = feature_mapping(X)
    
nums_samples = len(X_fm)
nums_features = len(X_fm[0])

w = [0.0] * nums_features
b = 0.0

epochs = 10000
learning_rate = 0.01

for epoch in range(epochs):
    loss_func = 0.0
    for i in range(nums_samples):
        
        z = 0
        for j in range(nums_features):
            z += w[j] * X_fm[i][j]
        z += b
        
        y_pred = sigmoid(z)
        error = y_pred - y[i]
        
        for j in range(nums_features):
            w[j] -= learning_rate * error * X_fm[i][j]   #stochastic
        
        b -= learning_rate * error
        
        loss_func += -(y[i] * math.log(y_pred + 1e-9) + (1 - y[i]) * math.log(1 - y_pred + 1e-9))
    
    if epoch % 1000 == 0:
        print("loss = ", loss_func / nums_samples)

for i in range(nums_features): 
    print(w[i])
print(b)

correct = 0
for i in range(nums_samples):
    z = sum(w[j] * X_fm[i][j] for j in range(nums_features)) + b
    y_pred = sigmoid(z)
    pred_label = 1 if y_pred >= 0.5 else 0
    if pred_label == y[i]:
        correct += 1
print("Accuracy:", correct / nums_samples)
        
        
            
            
    



    