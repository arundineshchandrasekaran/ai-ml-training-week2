from sklearn.linear_model import LinearRegression

x = [[1],[2],[3],[4],[5]]
y= [10,20,30,40,50]

model =LinearRegression()
model.fit(x,y)

prediction = model.predict([[6]])

print ("predicted marks:" ,prediction )


from sklearn.linear_model import LogisticRegression

x = [[1],[2],[3],[4],[5]]
y= [10,20,30,40,50]

model =LogisticRegression()
model.fit(x,y)

prediction = model.predict([[6]])
probability = model.predict([[5]])

print ("predicted marks:" ,prediction )
print (probability)