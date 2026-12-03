from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             precision_recall_curve, r2_score, roc_auc_score)

DOSSIER = Path(__file__).parent
FICHIER_DONNEES = DOSSIER.parent / "data" / "final_metropole" / "donnees_modeles.csv"
DOSSIER_MODELES = DOSSIER / "modeles"

# mêmes colonnes exclues que dans les notebooks 17a-c
EXCLUS = ["date_semaine", "date_cible", "annee", "annee_cible", "semaine", "jeu",
                 "TousAge_allergie_urgences", "cible", "pic", "moy4", "population"]

# DNN non retenu, pas d'inférence.
SCORES_DNN = pd.DataFrame(
    {"R2": [0.5956, 0.3546], "RMSE": [205.5229, 235.4378], "MAE": [151.5150, 173.6120]},
    index=["Train (2021-2023)", "Test (2024)"],
)

def charger_donnees():
    df = pd.read_csv(FICHIER_DONNEES, dtype={"code_dept": str})
    return df


def liste_variables(df):
    variables = []
    for c in df.columns:
        if c not in EXCLUS:
            variables.append(c)
    return variables


def charger_modeles():
    modeles = {
        "rl": joblib.load(DOSSIER_MODELES / "rl.joblib"),
        "rl_familles": joblib.load(DOSSIER_MODELES / "rl_familles.joblib"),

        "prep_svmr": joblib.load(DOSSIER_MODELES / "preprocessor_svr.joblib"),
        "svmr": joblib.load(DOSSIER_MODELES / "svmr.joblib"),

        "prep_xgb": joblib.load(DOSSIER_MODELES / "preprocessor_xgb.joblib"),
        "xgb": joblib.load(DOSSIER_MODELES / "xgb.joblib"),

        # RL quinzaine (notebook JAC_AutresTests), entraînée sur 2021-2022
        "rl_quinzaine": joblib.load(DOSSIER_MODELES / "rl_quinzaine.joblib"),
    }
    return modeles


def predictions_horizons(df, modeles):
    # 2024 seulement : RL t+1 (17a) et RL quinzaine, sans le SVMR
    test = df[df["jeu"] == "test"]
    res = test[["code_dept", "date_semaine", "date_cible", "cible"]].copy()
    res["pred_t1"] = modeles["rl"].predict(test[liste_variables(df)])

    # variables du modèle quinzaine, mêmes définitions que dans le notebook JAC
    X_q = pd.DataFrame({
        "y_lag0": test["TousAge_allergie_urgences"],
        "y_moy2": test["moyenne_passe_2w"],
        "sem_sin": test["semaine_sin"],
        "sem_cos": test["semaine_cos"],
    })
    quinzaine = modeles["rl_quinzaine"]
    res["pred_q"] = quinzaine["pipeline"].predict(X_q[quinzaine["features"]])

    # cible quinzaine : moyenne des semaines t+1 et t+2 du même département
    suivante = res.groupby("code_dept")["cible"].shift(-1)
    res["cible_q"] = (res["cible"] + suivante) / 2
    return res


def scores(y, pred):
    return {"R2": round(r2_score(y, pred), 4),
            "RMSE": round(mean_squared_error(y, pred) ** 0.5, 1),
            "MAE": round(mean_absolute_error(y, pred), 1)}


def predictions(df, modeles):
    # une ligne = un département, une semaine cible
    variables = liste_variables(df)
    X = df[variables]
    res = df[["code_dept", "date_semaine", "date_cible", "jeu", "cible", "pic", "moy4"]].copy()
    res["persistance"] = df["TousAge_allergie_urgences"]
    res["pred_rl"] = modeles["rl"].predict(X)

    X_svr = modeles["prep_svmr"].transform(X)
    res["pred_svmr"] = modeles["svmr"].predict(X_svr)

    X_xgb = modeles["prep_xgb"].transform(X)
    res["proba_pic"] = modeles["xgb"].predict_proba(X_xgb)[:, 1]
    return res


def table_scores(res, colonnes_pred):
    train_val = res[res["jeu"] != "test"]
    test = res[res["jeu"] == "test"]
    lignes = {}
    for nom, col in colonnes_pred.items():
        lignes[(nom, "Train (2021-2023)")] = scores(train_val["cible"], train_val[col])
        lignes[(nom, "Test (2024)")] = scores(test["cible"], test[col])
    table = pd.DataFrame(lignes).T
    table.index.names = ["Modèle", "Jeu"]
    return table


def reference(df, type_ref, k):
    # prédiction calculée directement sur les données, sans modèle
    # lag : taux de la semaine t-k (k = 0 : persistance)
    # moyenne : moyenne des k dernières semaines (k = 1 : persistance)
    lags = [df["TousAge_allergie_urgences"], df["lag_1_semaine_avant"],
            df["lag_2_semaines_avant"]]
    if type_ref == "lag":
        return lags[k]
    if k == 4:
        return df["moy4"]
    somme = lags[0]
    for i in range(1, k):
        somme = somme + lags[i]
    return somme / k


def scores_reference(df, type_ref, k):
    test = df[df["jeu"] == "test"]
    return scores(test["cible"], reference(test, type_ref, k))


def scores_familles(df, rl_familles, choix):
    ordre = list(rl_familles["familles"].keys())
    cle = []
    for nom in ordre:
        if nom in choix:
            cle.append(nom)
    variante = rl_familles["variantes"][tuple(cle)]
    test = df[df["jeu"] == "test"]
    pred = variante["pipeline"].predict(test[variante["variables"]])
    return scores(test["cible"], pred), len(variante["variables"])


def coefficients_rl(pipeline_rl, n=15):
    # coefficients sur variables standardisées 
    noms = pipeline_rl.named_steps["prep"].get_feature_names_out()
    coefs = pipeline_rl.named_steps["rl"].coef_
    table = pd.DataFrame({"variable": noms, "coefficient": coefs})
    table = table[table["variable"].str.startswith("num__")]
    table["variable"] = table["variable"].str.replace("num__", "", regex=False)
    table["abs"] = table["coefficient"].abs()
    table = table.sort_values("abs", ascending=False).head(n)
    return table[["variable", "coefficient"]]


def scores_alerte(res_test, seuil):
    alerte = (res_test["proba_pic"] >= seuil).astype(int)
    pic = res_test["pic"]
    vp = int(((alerte == 1) & (pic == 1)).sum())
    fp = int(((alerte == 1) & (pic == 0)).sum())
    fn = int(((alerte == 0) & (pic == 1)).sum())
    if vp + fp > 0:
        precision = vp / (vp + fp)
    else:
        precision = np.nan
    rappel = vp / (vp + fn)
    if vp > 0:
        fp_par_vp = fp / vp
    else:
        fp_par_vp = np.nan
    return {"vp": vp, "fp": fp, "fn": fn, "pics": vp + fn,
            "precision": precision, "rappel": rappel, "fp_par_vp": fp_par_vp}


def courbe_pr(res_test):
    precision, rappel, seuils = precision_recall_curve(res_test["pic"], res_test["proba_pic"])
    auc = roc_auc_score(res_test["pic"], res_test["proba_pic"])
    return precision, rappel, seuils, auc
