from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = load_iris()
X = data.data
y = data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42,
    stratify=y
)

# Parameter grid
param_grid = {
    'n_estimators': [50, 100, 150],
    'max_depth': [2, 3, 5, None],
    'min_samples_split': [2, 4, 6]
}

# Create Random Forest
rf = RandomForestClassifier(random_state=42)

# Grid Search with 5-fold CV
grid_search = GridSearchCV(
    rf,
    param_grid,
    cv=5,
    scoring='accuracy'
)

grid_search.fit(X_train, y_train)

# Best parameters
print("Best Parameters:")
print(grid_search.best_params_)

print("Best CV Score:")
print(grid_search.best_score_)

# Evaluate final model
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

print("Test Accuracy:")
print(accuracy_score(y_test, y_pred))

print("Train-Test Split: Splits data once.")
print("Cross Validation: Splits data into multiple folds.")