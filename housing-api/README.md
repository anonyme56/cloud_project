# Housing API

API REST permettant de prédire la valeur médiane d'un logement à partir de ses caractéristiques, en utilisant le dataset **California Housing**. Le modèle est entraîné avec Scikit-Learn, exposé via **FastAPI**, et conteneurisé avec **Docker**.

## Structure du projet

```
housing-api/
├── train.py          # Entraîne le modèle et génère model.joblib
├── app.py             # API FastAPI (endpoints /health, /predict, /predict_batch)
├── requirements.txt   # Dépendances Python
└── Dockerfile          # Conteneurisation de l'API
```

## Variables d'entrée du modèle

| Variable     | Description                  |
|--------------|-------------------------------|
| MedInc       | Revenu médian                 |
| HouseAge     | Âge moyen des logements       |
| AveRooms     | Nombre moyen de pièces        |
| AveBedrms    | Nombre moyen de chambres      |
| Population   | Population du quartier        |
| AveOccup     | Occupation moyenne            |
| Latitude     | Latitude                      |
| Longitude    | Longitude                     |

## Lancer le projet avec Docker (méthode recommandée)

C'est la seule méthode nécessaire. Le `Dockerfile` s'occupe de tout : installation des dépendances, entraînement du modèle, et lancement du serveur. Aucune commande Python à exécuter à la main.

### Pré-requis
Docker installé et démarré (`docker --version` pour vérifier).

### 1. Construire l'image

```bash
cd housing-api
docker build -t housing-api .
```

Cette commande installe les dépendances et entraîne le modèle pendant le build (le fichier `model.joblib` est généré à l'intérieur de l'image). Peut prendre 1 à 2 minutes.

### 2. Lancer le conteneur

```bash
docker run -p 8000:8000 housing-api
```

### 3. Tester l'API

Ouvrir dans le navigateur :
```
http://localhost:8000/docs
```

Documentation interactive (Swagger UI) où tu peux tester `/health`, `/predict` et `/predict_batch` directement.

### Vérifier / déboguer

```bash
docker ps                     # liste les conteneurs en cours d'exécution
docker logs <container_id>    # affiche les logs du conteneur
docker stop <container_id>    # arrête le conteneur
```

## Alternative : lancer en local sans Docker

Utile uniquement si tu n'as pas Docker installé ou que tu veux développer/débugger directement.

```bash
pip install -r requirements.txt
python train.py
uvicorn app:app --reload
```

L'API est alors disponible sur `http://127.0.0.1:8000/docs`.

## Endpoints disponibles

### `GET /health`
Vérifie que l'API fonctionne et que le modèle est bien chargé.

```bash
curl http://localhost:8000/health
```

Réponse :
```json
{"status": "ok", "model_loaded": true}
```

### `POST /predict`
Prédit la valeur d'un logement.

Entrée :
```json
{
  "MedInc": 8.3,
  "HouseAge": 41,
  "AveRooms": 6.9,
  "AveBedrms": 1.0,
  "Population": 322,
  "AveOccup": 2.5,
  "Latitude": 37.88,
  "Longitude": -122.23
}
```

Sortie :
```json
{"predicted_house_value": 4.85}
```

### `POST /predict_batch` (bonus)
Prédit plusieurs logements en une seule requête. Entrée : une liste d'objets JSON identiques au format ci-dessus.

```bash
curl -X POST http://localhost:8000/predict_batch \
  -H "Content-Type: application/json" \
  -d '[{"MedInc":8.3,"HouseAge":41,"AveRooms":6.9,"AveBedrms":1.0,"Population":322,"AveOccup":2.5,"Latitude":37.88,"Longitude":-122.23}]'
```

## Questions / Réponses

**1. Pourquoi sauvegarder le modèle entraîné ?**
Pour éviter de le ré-entraîner à chaque démarrage de l'API. L'entraînement est coûteux en temps et en calcul, alors que charger un fichier `.joblib` est quasi instantané.

**2. Pourquoi le modèle est-il chargé au démarrage de l'API ?**
Pour ne payer le coût de chargement qu'une seule fois et garder le modèle en mémoire, ce qui rend chaque requête `/predict` rapide.

**3. Pourquoi utilise-t-on 0.0.0.0 dans Docker ?**
`127.0.0.1` ne serait accessible que depuis l'intérieur du conteneur. `0.0.0.0` fait écouter le serveur sur toutes les interfaces réseau, ce qui permet d'atteindre le port exposé depuis l'extérieur du conteneur.

**4. Différence entre entraîner et servir un modèle ?**
Entraîner consiste à apprendre les paramètres du modèle à partir de données (étape coûteuse, faite une fois ou périodiquement). Servir consiste à utiliser un modèle déjà entraîné pour répondre à des requêtes en temps réel (étape rapide, répétée à chaque appel).

**5. Pourquoi Docker est-il utile pour déployer une API ML ?**
Il garantit un environnement reproductible (mêmes versions de Python et des librairies) quel que soit le poste de déploiement, facilite le passage à l'échelle, et isole l'application de son hôte.
