import flask
from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load the model artifact
model_path = os.path.join('model', 'wine_cultivar_model.pkl')
if os.path.exists(model_path):
    # The artifact is a dictionary containing the model and scaler
    artifact = joblib.load(model_path)
    model = artifact['model']
    scaler = artifact['scaler']
    features = artifact['features']
else:
    print("Model not found! Run model/model_development.py first.")
    model = None
    scaler = None
    features = []

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        if model is None:
            return render_template('index.html', prediction="Error: Model not loaded.", features=features)
        
        try:
            # Extract features from form in the correct order
            input_data = []
            for feature in features:
                val = float(request.form.get(feature))
                input_data.append(val)
            
            # Convert to array and scale
            input_array = np.array([input_data])
            scaled_data = scaler.transform(input_array)
            
            # Predict
            pred_class = model.predict(scaled_data)[0]
            
            # Map class to name (0, 1, 2) -> Cultivar 1, 2, 3
            # The dataset target names are Class 0, Class 1, Class 2 usually mapped to Cultivar 1, 2, 3
            cultivar_map = {0: "Cultivar 1", 1: "Cultivar 2", 2: "Cultivar 3"}
            prediction = cultivar_map.get(pred_class, f"Class {pred_class}")
            
        except Exception as e:
            prediction = f"Error: {str(e)}"

    return render_template('index.html', prediction=prediction, features=features)

if __name__ == '__main__':
    app.run(debug=True)
