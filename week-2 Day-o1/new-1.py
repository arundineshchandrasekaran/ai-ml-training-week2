import pandas as pd
from sklearn.tree import DecisionTreeClassifier

data = pd.DataFrame({
    "student+_hours" : [1,3,2,5,4,6,7,8]
    "attendance" : [40,50,14,25,30,40,78,45]
    "result" : [0,1,2,3,4,5,6,7]

    })

x = data[["study hours", "attendance"]]
y = data["result"]

model = DecisionTreeClassifier (
    criterion= "gini"
    max_depth= 3,5
    random_state= = 45
)

model.fit(x,y)

prediction =model.predict (([3,70]))

print("prediction :" , "pass" if prediction[0] == 1 else "fail")
print()