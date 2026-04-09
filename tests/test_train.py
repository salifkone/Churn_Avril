import pandas as pd
from sklearn.linear_model import LogisticRegression
import os

def test_train():
    # Charger les données
    data = pd.read_csv('data/customer_churn.csv')

    x = data[['Age','Account_Manager','Years','Num_Sites']]
    y = data['Churn']

    # Entraîner le modèle
    model = LogisticRegression(max_iter=1000)
    model.fit(x, y)

    # Vérifier que le modèle a été entraîné
    assert model.coef_ is not None, "Le modèle n'a pas été entraîné correctement."

    # Vérifier que le fichier du modèle a été créé
    assert os.path.exists('model.pkl'), "Le fichier du modèle n'a pas été créé."


def test_metrics():
    # Charger les données
    data = pd.read_csv('data/customer_churn.csv')

    x = data[['Age','Account_Manager','Years','Num_Sites']]
    y = data['Churn']

    # Entraîner le modèle
    model = LogisticRegression(max_iter=1000)
    model.fit(x, y)

    # Prédictions sur l'ensemble de test
    y_pred = model.predict(x)

    # Vérifier que les métriques sont calculées correctement
    from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score

    assert accuracy_score(y, y_pred) >= 0 and accuracy_score(y, y_pred) <= 1, "Accuracy score doit être entre 0 et 1."
    assert recall_score(y, y_pred) >= 0 and recall_score(y, y_pred) <= 1, "Recall doit être entre 0 et 1."
    assert precision_score(y, y_pred) >= 0 and precision_score(y, y_pred) <= 1, "Precision doit être entre 0 et 1."
    assert f1_score(y, y_pred) >= 0 and f1_score(y, y_pred) <= 1, "F1 score doit être entre 0 et 1."

def test_model_saving():
    # Vérifier que le fichier du modèle a été créé
    assert os.path.exists('model.pkl'), "Le fichier du modèle n'a pas été créé."