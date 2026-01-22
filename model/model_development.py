import pandas as pd
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
import joblib
import os

# 1. Load Dataset
data = load_wine()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['cultivar'] = data.target

# Available features in the dataset (sklearn names might differ slightly from prompt list, let's map them)
# sklearn features: ['alcohol', 'malic_acid', 'ash', 'alcalinity_of_ash', 'magnesium', 'total_phenols', 'flavanoids', 'nonflavanoid_phenols', 'proanthocyanins', 'color_intensity', 'hue', 'od280/od315_of_diluted_wines', 'proline']
# Prompt permitted list: alcohol, malic_acid, ash, alcalinity_of_ash, magnesium, total_phenols, flavanoids, color_intensity, hue, od280/od315_of_diluted_wines, proline
# Excluded by prompt implicitly: nonflavanoid_phenols, proanthocyanins (but we only need to pick 6 from the permitted list)

# 2. Feature Selection (Select 6)
# I will choose: alcohol, flavanoids, color_intensity, hue, proline, malic_acid
selected_features = ['alcohol', 'flavanoids', 'color_intensity', 'hue', 'proline', 'malic_acid']
X = df[selected_features]
y = df['cultivar']

# 3. Data Preprocessing
# Handling missing values: The sklearn wine dataset is clean, but we'll add a check
if X.isnull().sum().sum() > 0:
    print("Handling missing values...")
    X = X.fillna(X.mean())

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Feature Scaling (Mandatory)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Train Model (Random Forest)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# 5. Evaluate Model
y_pred = model.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# 6. Save Model and Scaler
# We need to save the scaler too to preprocess input in the web app!
output_dir = 'model'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Save as a dictionary or separate files. The prompt asks for 'wine_cultivar_model.pkl'. 
# I will save a dictionary containing both model and scaler to ensure easy loading.
artifact = {
    'model': model,
    'scaler': scaler,
    'features': selected_features
}

joblib.dump(artifact, os.path.join(output_dir, 'wine_cultivar_model.pkl'))
print(f"Model saved to {os.path.join(output_dir, 'wine_cultivar_model.pkl')}")
