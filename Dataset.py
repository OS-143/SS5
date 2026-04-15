import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

d = datasets.load_iris()

x = pd.DataFrame(d.data, columns=d.feature_names)
y = pd.Series(d.target)

print(x.describe())

xtr,xte,ytr,yte = train_test_split(x,y,test_size=0.3,random_state=0)

m = LogisticRegression(max_iter=200)
m.fit(xtr,ytr)

p = m.predict(xte)

a = accuracy_score(yte,p)

print("Accuracy:",a)