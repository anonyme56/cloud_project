# 1. Image Python légère
FROM python:3.11-slim

# 2. Répertoire de travail
WORKDIR /app

# 3. Copier les dépendances
COPY requirements.txt .

# 4. Installer les dépendances
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copier le code source (app.py, train.py, model.joblib s'il existe déjà)
COPY . .

# Entraîner le modèle pendant le build si model.joblib n'est pas déjà présent
RUN python train.py

# 6. Exposer le port 8000
EXPOSE 8000

# 7. Lancer l'application FastAPI avec Uvicorn (0.0.0.0 pour accepter les
#    connexions venant de l'extérieur du conteneur)
CMD ["uvicorn", "app:app", "--host", "localhost", "--port", "8000"]
