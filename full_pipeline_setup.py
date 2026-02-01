# File: insurance_training_final.py
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# --- 1. Data Loading ---
url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
df = pd.read_csv(url)

# --- 2. Preprocessing & Feature Engineering ---
df = df.dropna()
# Outlier Removal for BMI
Q1, Q3 = df['bmi'].quantile([0.25, 0.75])
IQR = Q3 - Q1
df = df[(df['bmi'] >= Q1 - 1.5 * IQR) & (df['bmi'] <= Q3 + 1.5 * IQR)]

# Engineering 'is_parent'
df['is_parent'] = df['children'].apply(lambda x: 1 if x > 0 else 0)

X = df.drop('charges', axis=1)
y = df['charges']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 3. Pipeline Creation ---
num_features = ['age', 'bmi', 'children', 'is_parent']
cat_features = ['sex', 'smoker', 'region']

preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(), num_features),
    ('cat', OneHotEncoder(handle_unknown='ignore', drop='first'), cat_features)
])

model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(random_state=42))
])

# --- 4. Hyperparameter Tuning ---
param_grid = {
    'regressor__n_estimators': [100, 200],
    'regressor__max_depth': [5, 10, None],
    'regressor__min_samples_split': [2, 5]
}

grid_search = GridSearchCV(model_pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1)
grid_search.fit(X_train, y_train)

# EXTRACT THE BEST MODEL
best_model = grid_search.best_estimator_

# --- 5. Final Evaluation ---
y_pred = best_model.predict(X_test)
print(f"Final R2 Accuracy: {r2_score(y_test, y_pred):.4f}")
print(f"Average Error: ${mean_absolute_error(y_test, y_pred):.2f}")

# --- 6. Save for Deployment ---
with open('insurance_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)