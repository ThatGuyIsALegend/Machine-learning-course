# 1) Predict price of a mercedez benz that is 4 yr old with mileage 45000
# 2) Predict price of a BMW X5 that is 7 yr old with mileage 86000
# 3) Tell me the score (accuracy) of your model. (Hint: use LinearRegression().score())

import pandas as pd
from sklearn.linear_model import LinearRegression
df = pd.read_csv('carprices.csv')

dummies = pd.get_dummies(df["Car Model"])

merged = pd.concat([df, dummies], axis='columns')

final = merged.drop(['Car Model', 'Mercedez Benz C class'], axis='columns')

X = final.drop(['Sell Price($)'], axis='columns')
y = final['Sell Price($)']

reg = LinearRegression()
reg.fit(X, y)

dataToPredict = pd.DataFrame({
    "Mileage": [45000, 86000],
    "Age(yrs)": [4, 7],
    "Audi A5": [0, 0],
    "BMW X5": [0, 1]
})
predictions = reg.predict(dataToPredict)
print("1) Predict price of a mercedez benz that is 4 yr old with mileage 45000\n {} \n".format(
    predictions[0]))
print("2) Predict price of a BMW X5 that is 7 yr old with mileage 86000\n {} \n".format(
    predictions[1]))
print("3) Tell me the score (accuracy) of your model. \n {} \n".format(
    reg.score(X, y)))
