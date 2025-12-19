# Find value of m, b, and appropiate learning rate
# stopping until current cost and previous cost are
# similar by a 1e-20 threshold
import numpy as np
import pandas as pd
import math
from sklearn.linear_model import LinearRegression


def gradient_descent(x, y):
    m_curr = b_curr = 0
    n = len(x)
    learning_rate = 0.0002
    cost = 0
    prev_cost = 1
    i = 0
    while not math.isclose(cost, prev_cost, rel_tol=1e-20):
        y_predicted = m_curr * x + b_curr
        prev_cost = cost
        cost = (1/n) * sum([val**2 for val in (y-y_predicted)])
        md = -(2/n)*sum(x*(y-y_predicted))
        bd = -(2/n)*sum(y-y_predicted)

        m_curr = m_curr - learning_rate * md
        b_curr = b_curr - learning_rate * bd

        print("m {}, b {}, cost {}, iteration {}".format(m_curr, b_curr, cost, i))

        i += 1


df = pd.read_csv("test_scores.csv")
x = np.array(df["math"])
y = np.array(df["cs"])


gradient_descent(x, y)
print("\n")

reg = LinearRegression()
reg.fit(df[["math"]], df["cs"])
print("Linear regression coeficient {}, intercept {}".format(
    reg.coef_, reg.intercept_))
