from sklearn.linear_model import LinearRegression
import pandas as pd

df = pd.read_csv('superstore.csv')

df2 = df[['Sales','Profit']].dropna()

x = df2[['Sales']]
y = df2['Profit']

model = LinearRegression()
model.fit(x,y)

print("Intercept: ",model.intercept_)
print("Slope: ",model.coef_[0])

print(f"Regression Model: Profit = {model.intercept_} + {model.coef_[0]} * Sales")