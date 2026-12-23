from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.tree import DecisionTreeClassifier

X, y = load_wine(return_X_y=True)
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=.2, random_state=42, stratify=y
)

print("Depth | Mean train macro-F1 | Mean validation macro-F1 | Validation SD")
for depth in [1, 2, 4, None]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    scores = cross_validate(
        model, X_dev, y_dev, cv=5, scoring='f1_macro',
        return_train_score=True
    )
    print(
        depth,
        round(scores['train_score'].mean(), 3),
        round(scores['test_score'].mean(), 3),
        round(scores['test_score'].std(), 3)
    )
