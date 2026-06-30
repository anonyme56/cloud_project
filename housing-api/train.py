"""
train.py
Entraîne un modèle de régression sur le dataset California Housing
et sauvegarde le modèle entraîné dans model.joblib.
"""

import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]


def main():
    # 1. Charger le dataset California Housing
    dataset = fetch_california_housing(as_frame=True)
    df = dataset.frame

    # 2. Séparer les variables explicatives (X) et la variable cible (y)
    X = df[FEATURES]
    y = df["MedHouseVal"]

    # 3. Créer un jeu d'entraînement et un jeu de test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 4. Entraîner un modèle de régression (Random Forest)
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # Évaluation rapide du modèle
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"MSE  : {mse:.4f}")
    print(f"R2   : {r2:.4f}")

    # 5. Sauvegarder le modèle entraîné dans model.joblib
    joblib.dump(model, "model.joblib")
    print("Modèle sauvegardé dans model.joblib")


if __name__ == "__main__":
    main()
