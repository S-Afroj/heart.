# train_model.py
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle

# Create synthetic heart disease data
np.random.seed(42)
num_samples = 1000

data = {
    'age': np.random.randint(20, 80, num_samples),
    'sex': np.random.randint(0, 2, num_samples),
    'cp': np.random.randint(0, 4, num_samples),  # chest pain type
    'trestbps': np.random.randint(90, 200, num_samples),  # resting blood pressure
    'chol': np.random.randint(120, 600, num_samples),  # cholesterol
    'fbs': np.random.randint(0, 2, num_samples),  # fasting blood sugar
    'restecg': np.random.randint(0, 3, num_samples),  # resting electrocardiographic results
    'thalach': np.random.randint(70, 220, num_samples),  # maximum heart rate achieved
    'exang': np.random.randint(0, 2, num_samples),  # exercise induced angina
    'oldpeak': np.round(np.random.uniform(0, 6, num_samples), 1),  # ST depression induced by exercise
    'slope': np.random.randint(0, 3, num_samples),  # slope of the peak exercise ST segment
    'ca': np.random.randint(0, 4, num_samples),  # number of major vessels
    'thal': np.random.randint(0, 3, num_samples),  # thalassemia
    'target': np.random.randint(0, 2, num_samples)  # heart disease (0 = no, 1 = yes)
}

df = pd.DataFrame(data)

# Split data into features and target
X = df.drop('target', axis=1)
y = df['target']

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train the model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Make predictions and calculate accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model accuracy: {accuracy:.2f}")

# Save the model
with open('model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("Model trained and saved as model.pkl")