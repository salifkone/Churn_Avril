from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np

app = Flask(__name__)

# Charger le modèle
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    age = data['Age']
    account_manager = data['Account_Manager']
    years = data['Years']
    num_sites = data['Num_Sites']
    
    # Préparer les données pour la prédiction
    features = np.array([[age, account_manager, years, num_sites]])
    
    # Faire la prédiction
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]  # Probabilité de churn (1)
    
    return jsonify({
        'prediction': int(prediction),
        'probability': float(probability)
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)