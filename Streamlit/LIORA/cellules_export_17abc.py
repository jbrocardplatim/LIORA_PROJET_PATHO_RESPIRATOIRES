# Cellules d'export à coller À LA FIN des notebooks 17a, 17b et 17c,
# après exécution de toutes les cellules existantes.
# Elles n'entraînent rien de nouveau (sauf les variantes de RL de 17a) :
# elles regroupent le prétraitement ajusté et le modèle déjà ajusté
# dans un seul pipeline, puis l'enregistrent pour Streamlit.


# ---------------------------------------------------------------------
# 17a - Régression linéaire : nouvelle cellule en fin de notebook
# ---------------------------------------------------------------------
import os
from itertools import combinations
import joblib

os.makedirs("../Streamlit/modeles", exist_ok=True)

# 1) le modèle complet, déjà ajusté sur 2021-2023 dans la cellule 10
joblib.dump(modele, "../Streamlit/modeles/rl.joblib")

# 2) les variantes par familles de variables
base = ["semaine_sin", "semaine_cos", "lag_1_semaine_avant",
        "lag_2_semaines_avant", "moyenne_passe_2w"]

familles = {
    "Département": ["code_dept"],
    "Météo": ["pression_mer", "tendance_pression_3h", "vent_direction", "vent_vitesse",
              "temperature_kelvin", "humidite_relative", "visibilite", "pression_station",
              "precipitation_3h", "tp_averses_ou_orages", "tp_brouillard",
              "tp_brume_fumee_ou_phenomenes_particuliers", "tp_neige_precipitation_solide",
              "tp_phenomenes_recents_derniere_heure", "tp_pluie_ou_bruine",
              "tp_sans_precipitation_visibilite_ou_nuages",
              "tp_tempete_poussiere_chasse_neige", "tp_temps_inconnu"],
    "Pollution": ["As in PM10", "BaP in PM10", "Cd in PM10", "Ni in PM10", "Pb in PM10",
                  "NO2", "O3", "PM10", "PM2.5", "SO2", "Chl in PM1", "NO3 in PM1",
                  "NH4 in PM1", "Org in PM1", "SO4 in PM1"],
    "Socio-éco et santé": ["prev_Maladie_Respi_Chronique_tsage_9",
                           "prev_calc_Maladie_Respi_Chronique_0-14_9",
                           "prev_calc_Maladie_Respi_Chronique_15-64_9",
                           "prev_calc_Maladie_Respi_Chronique_65+_9",
                           "pct_urbain", "pct_artisans", "pct_cadres", "pct_prof_inter",
                           "pct_employes", "pct_ouvriers", "pct_retraites",
                           "pct_sans_activite", "pct_agriculteurs",
                           "densite_generalistes", "densite_pediatres",
                           "densite_pneumologues", "densite_allergologues",
                           "densite_kines", "sos_present"],
}

# vérification : base + toutes les familles = les variables du modèle complet
toutes = list(base)
for nom in familles:
    toutes = toutes + familles[nom]
print("Variables oubliées :", set(variables) - set(toutes))
print("Variables en trop :", set(toutes) - set(variables))

noms_familles = list(familles.keys())
variantes = {}
for k in range(len(noms_familles) + 1):
    for choix in combinations(noms_familles, k):
        cols = list(base)
        for nom in choix:
            cols = cols + familles[nom]
        num = [c for c in cols if c != "code_dept"]
        etapes = [("num", StandardScaler(), num)]
        if "code_dept" in cols:
            etapes.append(("cat", OneHotEncoder(handle_unknown="ignore"), ["code_dept"]))
        pipe = Pipeline([("prep", ColumnTransformer(etapes)), ("rl", LinearRegression())])
        pipe.fit(X_train_val[cols], y_train_val)
        variantes[choix] = {"variables": cols, "pipeline": pipe}

joblib.dump({"base": base, "familles": familles, "variantes": variantes},
            "../Streamlit/modeles/rl_familles.joblib")

# contrôle : la variante avec toutes les familles doit redonner le R² test de la cellule 10
complet = variantes[tuple(noms_familles)]
print("Nombre de variantes :", len(variantes))
print("R² test variante complète :",
      round(r2_score(y_test, complet["pipeline"].predict(X_test[complet["variables"]])), 4))


# ---------------------------------------------------------------------
# 17b - SVMR : remplace la dernière cellule (export joblib actuel)
# ---------------------------------------------------------------------
import os
import joblib
import numpy as np
from sklearn.pipeline import Pipeline

os.makedirs("../Streamlit/modeles", exist_ok=True)

# preprocessor_svr et svr sont déjà ajustés sur 2021-2023 (cellules 3 et 5)
pipeline_svr = Pipeline([("prep", preprocessor_svr), ("svr", svr)])
joblib.dump(pipeline_svr, "../Streamlit/modeles/svmr.joblib")

# contrôle : mêmes prédictions que la cellule 5
ecart = np.abs(pipeline_svr.predict(X_test) - y_pred_test).max()
print("Écart maximal avec y_pred_test :", ecart)


# ---------------------------------------------------------------------
# 17b - SVMR : cellule suivante, figure SHAP pour Streamlit
# (réutilise shap_values et X_test_sample de la cellule SHAP)
# ---------------------------------------------------------------------
os.makedirs("../Streamlit/images", exist_ok=True)

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test_sample, max_display=15, show=False)
plt.title("Impact des variables (SHAP) - SVMR")
plt.tight_layout()
plt.savefig("../Streamlit/images/shap_svmr.png", dpi=120, bbox_inches="tight")
plt.show()
print("OK : images/shap_svmr.png")


# ---------------------------------------------------------------------
# 17c - XGBoost : remplace la dernière cellule (export joblib actuel)
# ---------------------------------------------------------------------
import os
import joblib
import numpy as np
from sklearn.pipeline import Pipeline

os.makedirs("../Streamlit/modeles", exist_ok=True)

# preprocessor_xgb et best_xgb sont déjà ajustés sur 2021-2023 (cellules 5 et 9)
pipeline_xgb = Pipeline([("prep", preprocessor_xgb), ("xgb", best_xgb)])
joblib.dump(pipeline_xgb, "../Streamlit/modeles/xgb.joblib")

# contrôle : mêmes probabilités que la cellule 9
ecart = np.abs(pipeline_xgb.predict_proba(X_test)[:, 1] - y_proba_test).max()
print("Écart maximal avec y_proba_test :", ecart)


# ---------------------------------------------------------------------
# 17c - XGBoost : cellule suivante, figure SHAP pour Streamlit
# (réutilise shap_values et X_test_xgb_df de la cellule SHAP)
# ---------------------------------------------------------------------
os.makedirs("../Streamlit/images", exist_ok=True)

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test_xgb_df, max_display=15, show=False)
plt.title("Impact des variables (SHAP) - XGBoost")
plt.tight_layout()
plt.savefig("../Streamlit/images/shap_xgb.png", dpi=120, bbox_inches="tight")
plt.show()
print("OK : images/shap_xgb.png")
