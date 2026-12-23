from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix

X, y = load_iris(return_X_y=True)
a, b, c, d = train_test_split(X, y, random_state=42, stratify=y)

search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    {'max_depth': [1, 2, 3, 5]},
    cv=5,
    scoring='f1_macro'
)
search.fit(a, c)
pred = search.predict(b)

print(search.best_params_)
print(confusion_matrix(d, pred))
print(classification_report(d, pred, zero_division=0))
