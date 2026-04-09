# Churn_Avril

Projet de prédiction de churn client utilisant un modèle de régression logistique.

## Description

Ce projet utilise un modèle de machine learning pour prédire si un client risque de se désabonner (churn) en fonction de plusieurs caractéristiques : âge, présence d'un account manager, nombre d'années et nombre de sites.

## Installation

1. Installer les dépendances :
   ```bash
   pip install -r requirements.txt
   ```

2. Entraîner le modèle (si nécessaire) :
   ```bash
   python Train.py
   ```

## Utilisation

### API Flask

Lancer l'application :
```bash
python app.py
```

L'API sera disponible sur `http://127.0.0.1:5000`.

### Avec Docker

#### Option 1 : Docker seul

1. Construire l'image Docker :
   ```bash
   docker build -t churn-api .
   ```

2. Lancer le conteneur :
   ```bash
   docker run -p 5000:5000 churn-api
   ```

#### Option 2 : Docker Compose (recommandé)

1. Lancer l'application :
   ```bash
   docker-compose up
   ```

L'API sera disponible sur `http://127.0.0.1:5000`.

### Endpoint de prédiction

- **URL** : `/predict`
- **Méthode** : POST
- **Corps** : JSON avec les paramètres
  ```json
  {
    "Age": 42,
    "Account_Manager": 0,
    "Years": 7.22,
    "Num_Sites": 8
  }
  ```
- **Réponse** :
  ```json
  {
    "prediction": 1,
    "probability": 0.75
  }
  ```

### Interface Utilisateur

Accédez à `http://127.0.0.1:5000` dans votre navigateur pour utiliser l'interface web.

## Fichiers

- `Train.py` : Script d'entraînement du modèle
- `app.py` : Application Flask avec API et interface web
- `model.pkl` : Modèle entraîné sauvegardé
- `data/customer_churn.csv` : Données d'entraînement
- `templates/index.html` : Interface utilisateur
- `requirements.txt` : Dépendances Python