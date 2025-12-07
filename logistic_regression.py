import numpy as np 
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

data = pd.read_csv("titanic_copy.csv")
print(data.describe())
print(data.info())

data = data[["Survived", "Pclass", "Sex", "Age"]]

#cheacking for empty values - column wise 
print(data.isna().sum())

#converting sex data to numerical form 
data["Sex"] = data["Sex"].map({"female":1, "male":0})

X = data[["Pclass", "Sex", "Age"]]
Y = data["Survived"]

x_train, x_test, y_train, y_test = train_test_split(X,Y, test_size = 0.2, random_state = 42) #spiltting the data to train 
model = LogisticRegression()
train = model.fit(x_train, y_train) #training the data 
predict = train.predict(x_test)
print(accuracy_score(y_test, predict))