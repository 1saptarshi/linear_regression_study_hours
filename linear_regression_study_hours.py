# Linear regression example: Study Hours -> Exam Score
# Python 3.7+; pip install pandas matplotlib scikit-learn numpy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# --- New dataset (larger + small noise) ---
# This simulates more realistic variation in exam scores.
np.random.seed(42)
study_hours = np.arange(1, 21)                      # 1 to 20 hours
true_scores = 5 + 4.5 * study_hours                # underlying linear relationship
noise = np.random.normal(loc=0.0, scale=6.0, size=study_hours.shape)
exam_scores = np.clip(true_scores + noise, 0, 100)  # clip to [0, 100]

data = {'Study_Hours': study_hours.tolist(),
        'Exam_Score': exam_scores.round(1).tolist()}

df = pd.DataFrame(data)
print("Dataset (first 10 rows):")
print(df.head(10))
print("\nDataset summary:")
print(df.describe())

# --- Visualization: scatter + regression line ---
plt.figure(figsize=(8, 5))
plt.scatter(df['Study_Hours'], df['Exam_Score'])
plt.xlabel("Study Hours")
plt.ylabel("Exam Score")
plt.title("Study Hours vs Exam Score (with noise)")

# Fit a quick regression to draw the line on full data (visual only)
vis_model = LinearRegression()
vis_model.fit(df[['Study_Hours']], df['Exam_Score'])
x_line = np.linspace(df['Study_Hours'].min(), df['Study_Hours'].max(), 100).reshape(-1, 1)
y_line = vis_model.predict(x_line)
plt.plot(x_line, y_line, linestyle='--', linewidth=2)
plt.tight_layout()
plt.show()

# --- Prepare features / target ---
X = df[['Study_Hours']]
y = df['Exam_Score']

# Split data into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTraining samples: {len(X_train)}, Testing samples: {len(X_test)}")

# Create & train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict scores for test data
y_pred = model.predict(X_test)

# Compare actual vs predicted
results = pd.DataFrame({'Study_Hours': X_test['Study_Hours'].values,
                        'Actual': y_test.values,
                        'Predicted': np.round(y_pred, 2)})
results = results.sort_values(by='Study_Hours')
print("\nActual vs Predicted (test set):")
print(results.to_string(index=False))

# Error metric
error = mean_absolute_error(y_test, y_pred)
print(f"\nMean Absolute Error: {error:.3f}")

# Single prediction
hours_studied = [[7.8]]
predicted_score = model.predict(hours_studied)
print(f"\nPredicted Exam Score for {hours_studied[0][0]} hours of study: {predicted_score[0]:.2f}")

# Optional: show coefficient & intercept
print(f"\nLearned linear model: score = {model.coef_[0]:.3f} * hours + {model.intercept_:.3f}")
