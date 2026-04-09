import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from sklearn.model_selection import train_test_split   
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression  
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, recall_score, precision_score, f1_score
import pickle

# charger les données
data = pd.read_csv('data/customer_churn.csv')

x = data[['Age','Account_Manager','Years','Num_Sites']]
# Selectionner la colonne cible 
y = data['Churn']

# Diviser les données en ensembles d'entraînement et de test
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Creation et entrainement du modele de regression logistique
model = LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)

# Sauvegarder le modèle
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

# Prédictions sur l'ensemble de test
y_pred = model.predict(x_test)

print("\n--- Métriques de performance du modèle sklearn ---")
print("Accuracy score : ", accuracy_score(y_test, y_pred))
print("Recall : ", recall_score(y_test, y_pred))
print("Precision : ", precision_score(y_test, y_pred))
print("F1 score : ", f1_score(y_test, y_pred))
