# Implementation-of-Logistic-Regression-Using-Gradient-Descent
## Name : GOKUL G
## Reg No: 212224040091
## AIM:
To write a program to implement the the Logistic Regression Using Gradient Descent.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
Step-1

Load dataset, drop unnecessary columns, and convert categorical values into numeric codes.

Step-2

Split data into features (X) and target (Y), then initialize model parameters (θ).

Step-3

Train the model using gradient descent with the sigmoid function to optimize θ.

Step-4

Predict outcomes on training and new data, evaluate accuracy, and display results.

## Program:
```
/*
Program to implement the the Logistic Regression Using Gradient Descent.
Developed by: Renick Fabian Rajesh
RegisterNumber:212224230227 
*/



import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
dataset=pd.read_csv("Placement_Data.csv")
dataset

dataset=dataset.drop("sl_no",axis=1)
dataset=dataset.drop("salary",axis=1)


dataset["gender"]=dataset["gender"].astype('category')
dataset["ssc_b"]=dataset["ssc_b"].astype('category')
dataset["hsc_b"]=dataset["hsc_b"].astype('category')
dataset["degree_t"]=dataset["degree_t"].astype('category')
dataset["workex"]=dataset["workex"].astype('category')
dataset["specialisation"]=dataset["specialisation"].astype('category')
dataset["status"]=dataset["status"].astype('category')
dataset["hsc_s"]=dataset["hsc_s"].astype('category')
dataset.dtypes


dataset["gender"]=dataset["gender"].cat.codes
dataset["ssc_b"]=dataset["ssc_b"].cat.codes
dataset["hsc_b"]=dataset["hsc_b"].cat.codes
dataset["degree_t"]=dataset["degree_t"].cat.codes
dataset["workex"]=dataset["workex"].cat.codes
dataset["specialisation"]=dataset["specialisation"].cat.codes
dataset["status"]=dataset["status"].cat.codes
dataset["hsc_s"]=dataset["hsc_s"].cat.codes
dataset


X=dataset.iloc[:,:-1].values
Y=dataset.iloc[:,-1].values
Y

theta=np.random.randn(X.shape[1])
y=Y
def sigmoid(z):
    return 1/(1+np.exp(-z))
def loss(theta,X,y):
    h=sigmoid(X.dot(theta))
    return -np.sum(y*np.log(h)+(1-y)*np.log(1-h))


def gradient_descent(theta,X,y,alpha,num_iterations):
    m = len(y)
    for i in range(num_iterations):
        h = sigmoid(X.dot(theta))
        gradient = X.T.dot(h-y)/m
        theta -= alpha*gradient
    return theta
theta = gradient_descent(theta,X,y,alpha=0.01,num_iterations=1000)

def predict(theta,X):
    h = sigmoid(X.dot(theta))
    y_pred = np.where(h>=0.5,1,0)
    return y_pred
y_pred = predict(theta,X)


accuracy=np.mean(y_pred.flatten()==y)
print("Accuracy:",accuracy)
print(y_pred)
print(Y)

xnew=np.array([[0,87,0,95,0,2,78,2,0,0,1,0]])
y_prednew=predict(theta,xnew)
print(y_prednew)
xnew=np.array([[0,0,0,0,0,2,8,2,0,0,1,0]])
y_prednew=predict(theta,xnew)
print(y_prednew)

```


## Output:

![WhatsApp Image 2025-12-04 at 11 12 55_c729a340](https://github.com/user-attachments/assets/e1b6f1ba-16e0-4662-bb59-b0e38135b243)

![WhatsApp Image 2025-12-04 at 11 13 28_b963fcc8](https://github.com/user-attachments/assets/ac3d575d-98ea-4a56-a017-a1b9c94cf708)

![WhatsApp Image 2025-12-04 at 11 13 43_27fbaab0](https://github.com/user-attachments/assets/33d747da-9f01-4d1e-be28-1c9d246090f9)

![WhatsApp Image 2025-12-04 at 11 13 58_0c76e731](https://github.com/user-attachments/assets/d790cd34-322e-4c6a-8d5c-f26d7139c52f)

![WhatsApp Image 2025-12-04 at 11 14 14_412d4554](https://github.com/user-attachments/assets/df51aa3e-369d-4404-993e-88541bb28609)

![WhatsApp Image 2025-12-04 at 11 14 34_66006907](https://github.com/user-attachments/assets/d8c140ed-9610-43e4-a961-6c8916feb8dc)

![WhatsApp Image 2025-12-04 at 11 14 53_3c580a0d](https://github.com/user-attachments/assets/4ce31afb-e567-46d4-86a0-8bcc67d12ab7)










## Result:
Thus the program to implement the the Logistic Regression Using Gradient Descent is written and verified using python programming.

