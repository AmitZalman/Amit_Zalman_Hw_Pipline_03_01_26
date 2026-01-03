import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score
import joblib 
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score

np.random.seed(0)

n = 200

# פיצ'רים בסקיילים שונים
salary = np.random.normal(100_000, 40_000, n)
kids = np.random.randint(0, 5, n)
experience = np.random.randint(1, 20, n)
credit_score = np.random.normal(680, 60, n)

X = np.column_stack([salary, kids, experience, credit_score])

# משתנה מטרה (0/1)
score = (
    0.00002 * salary
    + 0.4 * experience
    + 0.005 * credit_score
    - 0.8 * kids
    - 10
)

y = (score > 0).astype(int)

#    split train-test, 
x_train ,x_test , y_train , y_test = train_test_split(X ,y ,test_size = 0.2 , random_state = 42)

# ================= WITHOUT SCALING =================
model = LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)

y_pred_test = model.predict(x_test)
print(f"The accuracy (unscaled) is: {accuracy_score(y_test, y_pred_test)*100:.2f}%")

# ================= WITH SCALING =================

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

model_scaled = LogisticRegression(max_iter=1000)
model_scaled.fit(x_train_scaled, y_train)

y_pred_test_scaled = model_scaled.predict(x_test_scaled)
print(f"The accuracy (scaled) is: {accuracy_score(y_test, y_pred_test_scaled)*100:.2f}%")

# ================= WITH SCALING AND CROSS VALIDATION =================
cv_scores = cross_val_score(model_scaled, X, y, cv=5, scoring="accuracy")
print(f"Cross Validation scors are: {cv_scores}")
print(f"Mean CV accuracy: {cv_scores.mean()*100:.2f}%")


# ================= WITH SCALING AND CROSS VALIDATION USEING Pipline =================

#Create pipeline with scaler and model
model_piplined = Pipeline([
    ('scaler', StandardScaler()),
    ('logreg', LogisticRegression(max_iter=1000))
])

cv_scores = cross_val_score(model_piplined, X, y, cv=5, scoring="accuracy")

print("CV scores:", cv_scores)
print(f"Mean CV accuracy: {cv_scores.mean()*100:.2f}%")

#Train the model
model_piplined.fit(X, y)

#Save the model (with scaler)
model_filename = 'logreg_with_scaler.joblib'
joblib.dump(model_piplined, model_filename)
print(f"Model saved to {model_filename}")

# ================= SOLVING THE SAMPLE WITH SCALING AND CROSS VALIDATION USEING Pipline =================

sample = np.array([[120_000, 2, 10, 720]])

#Load the pipline
loaded_pipeline = joblib.load("logreg_with_scaler.joblib")
print("Pipeline loaded successfully")

pred = loaded_pipeline.predict(sample)
print("Prediction (0/1):", pred[0])

proba = loaded_pipeline.predict_proba(sample)
print(f"Probability for class 1: {proba[0][1]*100:.2f}%")
