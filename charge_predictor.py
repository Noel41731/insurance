import joblib
model = joblib.load("insurance_model.pkl")
age = int(input("Enter age:"))
gender = int(input("Enter gender:"))
bmi = float(input("Enter bmi:"))
children = int(input("Enter number of children:"))
smoker = int(input("Enter if he is a smoker or not:"))
region = int(input("Enter where he lives:"))
print(model.predict([[age,gender,bmi,children,smoker,region]]))