'''
1) Now do some exploratory data analysis to figure out which variables have
   direct and clear impact on employee retention (i.e. whether they leave the
   company or continue to work)

2) Plot bar charts showing impact of employee salaries on retention

3) Plot bar charts showing corelation between department and employee
   retention

4) Now build logistic regression model using variables that were narrowed
   down in step 1

5) Measure the accuracy of the model
'''

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv('./HR_comma_sep.csv')

pd.crosstab(df.salary, df.left).plot(kind='bar')
plt.show()

# Prepare data
df = pd.concat([df, pd.get_dummies(df['Department'])],
               axis="columns").drop(["Department", "technical"], axis="columns")
df = pd.concat([df, pd.get_dummies(df['salary'])],
               axis="columns").drop(["salary", "low"], axis="columns")

print(df.groupby('left').mean())

# Model
X_train, X_test, y_train, y_test = train_test_split(
    df[['satisfaction_level', 'average_montly_hours', 'medium', 'high']], df['left'], test_size=0.2)
reg = LogisticRegression()

reg.fit(X_train, y_train)
print("Score: {}".format(reg.score(X_test, y_test)))
