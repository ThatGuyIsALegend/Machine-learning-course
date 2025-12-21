import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn import tree
from sklearn.model_selection import train_test_split

data = pd.read_csv('titanic.csv')

inputs = data.drop(['PassengerId', 'Survived', 'Name', 'SibSp',
                    'Parch', 'Ticket', 'Cabin', 'Embarked'], axis='columns')
target = data['Survived']

label_encoder = LabelEncoder()

inputs['Sex_n'] = label_encoder.fit_transform(inputs['Sex'])

inputs_n = inputs.drop('Sex', axis='columns')
inputs_n['Age'] = inputs_n['Age'].fillna(inputs_n['Age'].mean())

X_train, X_test, y_train, y_test = train_test_split(
    inputs_n, target, test_size=0.2)

model = tree.DecisionTreeClassifier()
model.fit(X_train, y_train)

print('Score:', model.score(X_test, y_test))
