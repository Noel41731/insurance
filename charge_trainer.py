import pandas as pd
import sklearn.linear_model as lm
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,r2_score
import math
import joblib
mydata = pd.read_csv("insurance.csv")
le = LabelEncoder()
mydata["gender"] = le.fit_transform(mydata[["sex"]])
mydata["smoker_encoded"] = le.fit_transform(mydata[["smoker"]])
mydata["region_encoded"] = le.fit_transform(mydata[["region"]])
x = mydata[["age","gender","bmi","children","smoker_encoded","region_encoded"]]
y = mydata[["charges"]]
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.39)
print(x_train)
print(y_train)
model = lm.LinearRegression()
model.fit(x_train,y_train)
y_pred = model.predict(x_test)
print("MSE:",mean_squared_error(y_pred,y_test))
print("RMSE:",math.sqrt(mean_squared_error(y_pred,y_test)))
print("R2 score:",r2_score(y_pred,y_test))
joblib.dump(model,"insurance_model.pkl")
print("training is complete and model has been completed")