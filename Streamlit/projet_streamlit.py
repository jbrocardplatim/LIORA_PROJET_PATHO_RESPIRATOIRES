# cd Streamlit && streamlit run projet_streamlit.py

# Présentation du rendu 3, mardi 8 décembre
# Chargemetn des modèles et prédictions dans projet_app.py

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import projet_app as app

st.set_page_config(page_title="Pathologies respiratoires", layout="wide")
IMAGES = Path(__file__).parent / "images"


@st.cache_data
def donnees():
    return app.charger_donnees()


@st.cache_resource
def modeles():
    return app.charger_modeles()


@st.cache_data
def predictions():
    # SVMR sur ~20 000 lignes : quelques secondes, une seule fois
    return app.predictions(donnees(), modeles())


def image(nom, legende=None, largeur=None):
    chemin = IMAGES / nom
    if chemin.exists():
        if largeur is None:
            st.image(str(chemin), caption=legende)
        else:
            st.image(str(chemin), caption=legende, width=largeur)
    else:
        st.warning(f"Image manquante : images/{nom}")


def choix_dept_semaine(res_test, cle):
    c1, c2 = st.columns(2)
    depts = sorted(res_test["code_dept"].unique())
    dept = c1.selectbox("Département", depts, index=depts.index("13"), key=cle + "_dept")
    semaines = sorted(res_test["date_cible"].unique())
    semaine = c2.selectbox("Semaine à prédire (2024)", semaines, index=20, key=cle + "_sem")
    return dept, semaine


def courbe_dept(res_test, dept, colonnes, semaine=None):
    sous = res_test[res_test["code_dept"] == dept].set_index("date_cible")
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.plot(sous.index, sous["cible"], color="black", linewidth=2, label="Observé")
    for nom, col in colonnes.items():
        ax.plot(sous.index, sous[col], linestyle="--", label=nom)
    if semaine is not None:
        ax.axvline(semaine, color="grey", alpha=0.5)
    ax.set_ylabel("Taux pour 100 000 passages")
    ax.set_xticks(sous.index[::4])
    ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    st.pyplot(fig)


# saisons pour la page régression linéaire ---
# saisons : (nom, première semaine, dernière semaine, couleur)
SAISONS = [
    ("Hiver", 1, 11, "#cfe2f3"),
    ("Printemps", 12, 24, "#d9ead3"),
    ("Été", 25, 37, "#f4cccc"),
    ("Automne", 38, 50, "#fff2cc"),
    ("Hiver", 51, 52, "#cfe2f3"),
]


def bandes_saisons(ax):
    # la semaine n est à la position n - 1 sur l'axe
    deja = []
    for nom, debut, fin, couleur in SAISONS:
        if nom in deja:
            label = None
        else:
            label = nom
            deja.append(nom)
        ax.axvspan(debut - 1.5, fin - 0.5, color=couleur, alpha=0.6, label=label, zorder=0)


def courbe_dept_saisons(res_test, dept, colonnes, semaine=None):
    # même courbe que courbe_dept, avec les saisons en fond
    sous = res_test[res_test["code_dept"] == dept].set_index("date_cible")
    fig, ax = plt.subplots(figsize=(11, 3.5))
    bandes_saisons(ax)
    ax.plot(sous.index, sous["cible"], color="black", linewidth=2, label="Observé")
    for nom, col in colonnes.items():
        ax.plot(sous.index, sous[col], linestyle="--", label=nom)
    if semaine is not None:
        ax.axvline(semaine, color="grey", alpha=0.5)
    ax.set_ylabel("Taux pour 100 000 passages")
    ax.set_xticks(sous.index[::4])
    ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.grid(alpha=0.3)
    st.pyplot(fig)

PAGES = [
    "Accueil",
    "1. Objectif et données",
    "1. Prétraitements",
    "1. Régression linéaire",
    "2. Modèles supplémentaires",
    "2. Alerte de pics",
    "2. Optimisations",
    "2. Importance des variables",
    "3. Autocritique",
    "4. Perspectives",
]
st.sidebar.title("Sommaire")
page = st.sidebar.radio("Aller à", PAGES)

df = donnees()

# ---------------------------------------------------------------------
if page == "Accueil":
    st.title("Prédiction de l'incidence des pathologies respiratoires")
    image("garde.png", largeur=800)
    st.markdown("""
Réalisé par : Monika LUDANYI, Mathilde BOLLECKER, Jacques BROCARD, Margaux LAGIER
(#sep26_cds_pathologies_respiratoires)

Projet suivi par : Romain LESIEUR
""")

# ---------------------------------------------------------------------
elif page == "1. Objectif et données":
    st.title("Objectif et données")
    st.markdown("""
**Objectif** : anticiper, pour chaque département, le recours aux urgences pour allergie
la semaine suivante (t+1), à partir des données de la semaine en cours.

**Cible** : `TousAge_allergie_urgences`, un taux pour 100 000 passages aux urgences.

**Sources** : Santé publique France (cible), Geod'Air (pollution), SYNOP (météo),
INSEE (CSP, urbanisation), Ameli (densités de soignants) + RNSA (pollens)
""")
    st.subheader("La cible dans deux départements")
    depts = sorted(df["code_dept"].unique())
    c1, c2 = st.columns(2)
    d1 = c1.selectbox("Département 1 (magenta)", depts, index=depts.index("13"))
    d2 = c2.selectbox("Département 2 (vert)", depts, index=depts.index("23"))
    series = df[df["code_dept"].isin([d1, d2])].pivot(
        index="date_semaine", columns="code_dept", values="TousAge_allergie_urgences")
    if d1 == d2:
        st.line_chart(series[[d1]], color=["#E020E0"])
    else:
        st.line_chart(series[[d1, d2]], color=["#E020E0", "#20A040"])
    st.caption("Taux hebdomadaire 2021-2024.")

# ---------------------------------------------------------------------
elif page == "1. Prétraitements":
    st.title("Prétraitements communs")
    st.markdown("""
Un seul pipeline pour tous les modèles (notebook 16) :

- nettoyage des colonnes redondantes, prévalences décalées à N-1 (plus de fuite) ;
- saisonnalité : semaine encodée en sinus et cosinus ;
- historique : taux à t-1 et t-2, moyenne des 2 dernières semaines ;
- découpage selon l'année de la semaine cible : entraînement 2021-2023, test 2024 ;
- pic : semaine dans les 10 % les plus hautes de son département (seuil calculé sans 2024) ;
- standardisation et encodage du département, ajustés sur l'entraînement seul.
""")
    st.subheader("Proportion de semaines de pic")
    pics = pd.DataFrame({
        "Train (2021-2023)": [round(100 * df.loc[df["jeu"] != "test", "pic"].mean(), 1)],
        "Test (2024)": [round(100 * df.loc[df["jeu"] == "test", "pic"].mean(), 1)],
    }, index=["Pics (%)"])
    st.table(pics)
    st.subheader("Références naïves sur le test 2024")
    c1, c2 = st.columns(2)
    type_ref = c1.radio("Référence", ["Un seul lag", "Moyenne des dernières semaines"])
    if type_ref == "Un seul lag":
        k = c2.select_slider("Lag (0 = persistance)", [0, 1, 2], value=0)
        sc = app.scores_reference(df, "lag", k)
    else:
        k = c2.select_slider("Nombre de semaines (1 = persistance)", [1, 2, 3, 4], value=4)
        sc = app.scores_reference(df, "moyenne", k)
    c1, c2, c3 = st.columns(3)
    c1.metric("R²", sc["R2"])
    c2.metric("RMSE", sc["RMSE"])
    c3.metric("MAE", sc["MAE"])
    st.caption("Tout modèle doit faire mieux que la meilleure de ces références.")

# ---------------------------------------------------------------------
elif page == "1. Régression linéaire":
    st.title("Régression linéaire")
    res = predictions()
    res_test = res[res["jeu"] == "test"]

    st.subheader("Performances")
    st.table(app.table_scores(res, {"Régression linéaire": "pred_rl"}))
    mae = app.scores(res_test["cible"], res_test["pred_rl"])["MAE"]
    moyenne = res_test["cible"].mean()
    st.caption(f"MAE de {mae:.0f} pour un taux moyen de {moyenne:.0f} sur 2024 : "
               f"erreur moyenne d'environ {100 * mae / moyenne:.0f} % du niveau moyen.")

    st.subheader("Démonstration")
    dept, semaine = choix_dept_semaine(res_test, "rl")
    ligne = res_test[(res_test["code_dept"] == dept) & (res_test["date_cible"] == semaine)].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Prédiction RL", f"{ligne['pred_rl']:.0f}")
    c2.metric("Observé", f"{ligne['cible']:.0f}")
    c3.metric("Persistance", f"{ligne['persistance']:.0f}")
    c4.metric("Moyenne 4 semaines", f"{ligne['moy4']:.0f}")
    courbe_dept_saisons(res_test, dept, {"Régression linéaire": "pred_rl",
                                         "Moyenne 4 semaines": "moy4"}, semaine)

    st.subheader("Saisonnalité")
    # moyenne de tous les départements, sur les années d'entraînement (sans 2024)
    entrainement = df[df["jeu"] != "test"].copy()
    entrainement["semaine_cible"] = entrainement["date_cible"].str[-2:].astype(int)
    profil = entrainement.groupby("semaine_cible").agg(taux=("cible", "mean"),
                                                        pics=("pic", "mean"))
    fig, ax = plt.subplots(figsize=(11, 3.5))
    bandes_saisons(ax)
    # barres : part des semaines de pic (axe de gauche)
    ax.bar(profil.index - 1, 100 * profil["pics"], color="dimgray", alpha=0.4,
           label="Semaines de pic (%)")
    ax.set_ylabel("Semaines de pic (%)")
    ax.set_xticks(range(0, 52, 4))
    ax.set_xticklabels(["S" + str(s) for s in range(1, 53, 4)])
    # courbe : taux moyen (axe de droite)
    ax2 = ax.twinx()
    ax2.plot(profil.index - 1, profil["taux"], color="black", linewidth=2,
             label="Taux moyen (2021-2023)")
    ax2.set_ylabel("Taux pour 100 000 passages")
    lignes1, noms1 = ax.get_legend_handles_labels()
    lignes2, noms2 = ax2.get_legend_handles_labels()
    ax.legend(lignes2 + lignes1, noms2 + noms1, fontsize=8,
              loc="upper left", bbox_to_anchor=(1.08, 1))
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    st.markdown("Les pics se concentrent en été : de la semaine 22 à la semaine 37, "
                "plus de 10 % des semaines sont des pics, avec un maximum mi-juillet. "
                "C'est ce cycle que la RL capte avec `semaine_sin` et `semaine_cos`.")

    st.subheader("Qu'apportent les variables exogènes ?")
    rl_familles = modeles()["rl_familles"]
    st.caption("Base toujours présente : " + ", ".join(rl_familles["base"]) + ". "
               "Département = code du département encodé en one-hot.")
    choix = st.multiselect("Familles ajoutées à la base",
                           list(rl_familles["familles"].keys()),
                           default=list(rl_familles["familles"].keys()))
    sc, n = app.scores_familles(df, rl_familles, choix)
    sc_base, n_base = app.scores_familles(df, rl_familles, [])
    c1, c2, c3 = st.columns(3)
    c1.metric("R² test", sc["R2"], f"{sc['R2'] - sc_base['R2']:+.3f} vs base")
    c2.metric("MAE test", sc["MAE"], f"{sc['MAE'] - sc_base['MAE']:+.1f} vs base",
              delta_color="inverse")
    c3.metric("Nombre de variables", n)
    st.markdown("L'essentiel de la performance vient de l'historique récent et de la saison : "
                "toutes les variables exogènes réunies n'ajoutent qu'environ 0,02 point de R².")

# ---------------------------------------------------------------------
elif page == "2. Modèles supplémentaires":
    st.title("Modèles supplémentaires")
    res = predictions()
    res_test = res[res["jeu"] == "test"]
    cols = {"Régression linéaire": "pred_rl", "SVMR": "pred_svmr"}

    st.subheader("RL et SVMR")
    st.table(app.table_scores(res, cols))

    st.subheader("Démonstration")
    dept, semaine = choix_dept_semaine(res_test, "svmr")
    ligne = res_test[(res_test["code_dept"] == dept) & (res_test["date_cible"] == semaine)].iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Prédiction SVMR", f"{ligne['pred_svmr']:.0f}")
    c2.metric("Prédiction RL", f"{ligne['pred_rl']:.0f}")
    c3.metric("Observé", f"{ligne['cible']:.0f}")
    courbe_dept(res_test, dept, cols, semaine)

    modele = st.radio("Diagnostic du modèle", list(cols.keys()), horizontal=True)
    pred = res_test[cols[modele]]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Distribution des résidus (test 2024)**")
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(res_test["cible"] - pred, bins=60)
        ax.axvline(0, color="red", linestyle="--")
        ax.set_xlabel("Observé - prédit")
        ax.set_ylabel("Nombre de semaines-départements")
        st.pyplot(fig)
    with c2:
        st.markdown("**Graphique de parité (test 2024)**")
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(res_test["cible"], pred, s=4, alpha=0.3)
        lim = [0, res_test["cible"].max()]
        ax.plot(lim, lim, color="red", linestyle="--")
        ax.set_xlabel("Observé")
        ax.set_ylabel("Prédit")
        st.pyplot(fig)

# ---------------------------------------------------------------------
elif page == "2. Alerte de pics": 
    st.title("Alerte de pics (XGBoost)")
    st.info(
    "**Seuil épidémiologique (90ᵉ percentile)** : définit la cible « pic » propre "
    "à chaque département (calculé sur l'historique d'entraînement 2021–2023 "
    "uniquement, puis appliqué sur 2024 sans recalcul, pour éviter la fuite de "
    "données). En dessous, le département est dans 90 % de son activité "
    "habituelle ; au-dessus, il bascule dans les 10 % de semaines les plus "
    "tendues de son historique, avec un seuil adapté au volume local (ex. ~15 "
    "passages/semaine en zone rurale vs ~400 dans les Bouches-du-Rhône, `13`).\n\n"
    "**Seuil de probabilité d'alerte (curseur)** : règle la décision de "
    "déclencher une alerte à partir de la probabilité prédite par XGBoost "
    "(par défaut `0.50`). L'augmenter rend la détection plus sélective : "
    "moins de fausses alertes (meilleure précision), mais un rappel plus bas "
    "(risque de manquer davantage de pics)."
    )
    res = predictions()
    res_test = res[res["jeu"] == "test"]

    # le curseur s'arrête à la probabilité maximale observée en 2024
    p_max = float(res_test["proba_pic"].max())
    seuil = st.slider("Seuil de probabilité d'alerte", 0.05, round(p_max - 0.005, 2), 0.50, 0.01)
    st.caption(f"Probabilité maximale donnée par le modèle sur 2024 : {p_max:.2f}")
    sa = app.scores_alerte(res_test, seuil)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pics détectés", f"{sa['vp']} / {sa['pics']}")
    c2.metric("Rappel", f"{sa['rappel']:.2f}")
    if sa["vp"] + sa["fp"] > 0:
        c3.metric("Précision", f"{sa['precision']:.2f}")
    else:
        c3.metric("Précision", "aucune alerte")
    if sa["vp"] > 0:
        c4.metric("Fausses alertes", sa["fp"], f"{sa['fp_par_vp']:.1f} par vrai pic",
                  delta_color="off")
    else:
        c4.metric("Fausses alertes", sa["fp"])

    precision, rappel, seuils, auc = app.courbe_pr(res_test)
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(rappel, precision)
        ax.scatter([sa["rappel"]], [sa["precision"]], color="red", zorder=3,
                   label=f"seuil {seuil:.2f}")
        ax.axhline(res_test["pic"].mean(), color="grey", linestyle=":", label="hasard")
        ax.set_xlabel("Rappel")
        ax.set_ylabel("Précision")
        ax.set_title(f"Courbe précision-rappel (ROC-AUC = {auc:.3f})")
        ax.legend()
        st.pyplot(fig)
    with c2:
        depts = sorted(res_test["code_dept"].unique())
        dept = st.selectbox("Département", depts, index=depts.index("13"))
        sous = res_test[res_test["code_dept"] == dept].set_index("date_cible")
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(sous.index, sous["proba_pic"], label="Probabilité de pic")
        ax.axhline(seuil, color="red", linestyle="--", label="Seuil")
        semaines_pic = sous.index[sous["pic"] == 1]
        ax.scatter(semaines_pic, [1.02] * len(semaines_pic), marker="v", color="black",
                   label="Pic observé")
        ax.set_ylim(0, 1.08)
        ax.set_xticks(sous.index[::8])
        ax.tick_params(axis="x", rotation=45)
        ax.legend(fontsize=8)
        st.pyplot(fig)
    st.caption("Seuil de 0,50 = seuil par défaut de predict(), celui du rapport.")

# ---------------------------------------------------------------------
elif page == "2. Optimisations":
    st.title("Optimisations et choix des modèles")
    res = predictions()
    table = app.table_scores(res, {"Régression linéaire": "pred_rl", "SVMR": "pred_svmr"})
    dnn = app.SCORES_DNN.copy()
    dnn.index = pd.MultiIndex.from_product([["DNN"], dnn.index], names=["Modèle", "Jeu"])
    complet = pd.concat([table, dnn])

    # tableau en Markdown : lignes du DNN entièrement en italique
    lignes = ["| Modèle | Jeu | R² | RMSE | MAE |", "|---|---|---:|---:|---:|"]
    for (modele, jeu), sc in complet.iterrows():
        cellules = [modele, jeu, f"{sc['R2']:.4f}", f"{sc['RMSE']:.1f}", f"{sc['MAE']:.1f}"]
        if modele == "DNN":
            italiques = []
            for c in cellules:
                italiques.append(f"*{c}*")
            cellules = italiques
        lignes.append("| " + " | ".join(cellules) + " |")
    st.markdown("\n".join(lignes))

    st.markdown("""
**Hyperparamètres retenus** (notebooks 17b à 17d) :

- SVMR : noyau RBF, C = 100, epsilon = 1,5, gamma = 0,01 ;
- XGBoost : 100 arbres, learning rate 0,05, profondeur 5, subsample 0,75,
  poids de la classe pic = ratio négatifs / positifs ;
- *DNN : 81 409 paramètres.*

*Le DNN est écarté : meilleur en entraînement, moins bon que RL en test = surapprentissage.*
""")

# ---------------------------------------------------------------------
elif page == "2. Importance des variables":
    st.title("Importance des variables")
    st.subheader("Régression linéaire : coefficients standardisés")
    coefs = app.coefficients_rl(modeles()["rl"]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    couleurs = []
    for c in coefs["coefficient"]:
        if c > 0:
            couleurs.append("tab:red")
        else:
            couleurs.append("tab:blue")
    ax.barh(coefs["variable"], coefs["coefficient"], color=couleurs)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Coefficient (variables standardisées)")
    ax.grid(axis="x", alpha=0.3)
    st.pyplot(fig)
    st.warning("Attention : problème de colinéarité entre la prévalence tous âges et les prévalences par âge (0-14, 15-64, 65+). C'est également le cas pour les catégories socio-professionnelles. Pour ces variables, les coefficients ne sont pas fiables : ils ne peuvent pas être interprétés, ni lus comme des variables importantes pour ce modèle.")
    st.subheader("SHAP")
    c1, c2 = st.columns(2)
    with c1:
        image("shap_svmr.png", "SVMR : axe dans l'unité de la cible")
    with c2:
        image("shap_xgb.png", "XGBoost : axe en log-odds")
    st.caption("On compare les rangs et le sens des effets, pas les amplitudes.")

# ---------------------------------------------------------------------
elif page == "3. Autocritique":
    st.title("Autocritique")
    st.markdown("""
- **Cible mal comprise au départ** : TousAges_allergie_urgence
- **Fuites temporelles** : interpolation faite avant le découpage ; CSP (INSEE 2022)
  et densités Ameli 2024 inconnues au moment des prévisions (ci-dessous).
- **Validation croisée** : TimeSeriesSplit coupe une même semaine entre départements.
- **Seuil de 330 000 habitants** choisi sur le jeu de test.
- **Harmonisation tardive** du prétraitement entre membres du groupe.
""")
    image("ameli_2021_2024.png", "Densités de professionnels, Ameli 2021 vs 2024")

# ---------------------------------------------------------------------
elif page == "4. Perspectives":
    st.title("Perspectives")
    st.markdown("""
- **Mieux exploiter les données disponibles** : 
- **Enrichir les données** : 
- **Rapprocher la prévision d'un usage réel** : 
""")
