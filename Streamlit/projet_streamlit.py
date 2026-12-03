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


@st.cache_data
def predictions_horizons():
    # RL t+1 et RL quinzaine sur 2024 : instantané, pas de SVMR
    return app.predictions_horizons(donnees(), modeles())


@st.cache_data
def pollens():
    return pd.read_csv(IMAGES / "POLLEN2022.csv", sep=";", decimal=",", index_col=0)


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

    st.title("Autocritique et enseignements méthodologiques")
    st.caption("Prédiction des taux de passages aux urgences pour allergie")

    tab1, tab2, tab3, tab4 = st.tabs([
        "1. Périmètre et cible",
        "2. Données et méthodologie",
        "3. Harmonisation",
        "4. Enseignements"
    ])


     # 1. PÉRIMÈTRE ET CIBLE

    with tab1:
        st.header("Avons-nous prédit la bonne cible ?")

        c1, c2, c3 = st.columns(3)

        c1.info("Asthme\n\nNon modélisé")
        c2.success("Allergie\n\nTous âges confondus")
        c3.info("Bronchiolite\n\nNon modélisée")

        st.subheader("Compréhension de la variable cible")

        gauche, droite = st.columns(2)

        gauche.markdown("**Hypothèse initiale**")
        gauche.info("Allergies respiratoires\n\nMétéo, pollution, facteurs environnementaux")

        droite.markdown("**Contenu réel de l'indicateur**")
        droite.info("Allergies au sens large\n\nUrticaires, chocs anaphylactiques, œdèmes angioneurotiques, allergies non précisées")

        st.warning("Adéquation partielle entre nos hypothèses et la cible. Impact sur les performances non quantifié.")

    # 2. DONNÉES ET MÉTHODOLOGIE

    with tab2:
        st.header("Qualité des données et rigueur méthodologique")

        tab2a, tab2b, tab2c, tab2d = st.tabs([
            "Qualité des données",
            "Fuites temporelles",
            "Validation croisée",
            "Indépendance du jeu de test"
        ])

        with tab2a:

            c1, c2 = st.columns(2)

            c1.metric("Profondeur temporelle", "4 années")
            c1.caption("2021–2024 : peu de cycles saisonniers")

            c2.markdown("**Sources hétérogènes**")
            c2.write("Interpolation temporelle et extrapolation spatiale")

            # Exemple fictif : les valeurs ne viennent pas du dataset.

            fig, ax = plt.subplots(figsize=(8, 2.8))

            ax.plot([1, 2, 3], [4, 6, 3], "o-", color="teal", label="Observations")
            ax.plot([3, 4, 5, 6], [3, 5, 7, 9], "o--", color="darkorange", label="Interpolation")
            ax.plot([6, 7], [9, 5], "o-", color="teal")

            ax.set_xlabel("Temps (semaines fictives)")
            ax.set_ylabel("Valeur illustrative")
            ax.legend(frameon=False)
            ax.spines[["top", "right"]].set_visible(False)

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            
            st.caption("Schéma pédagogique : valeurs fictives, non issues du dataset.")

            st.warning("Risques : artefacts statistiques, atténuation des variations locales, corrélations artificielles et utilisation potentielle de valeurs futures. Impact non évalué.")

        with tab2b:

            st.subheader("Exemple : prévalences annuelles CNAM")

            choix = st.radio(
                "Version",
                ["Rendu 2 — Initial", "Rendu 3 — Corrigé"],
                horizontal=True,
                key="auto_cnam"
            )

            corrige = choix == "Rendu 3 — Corrigé"
            couleur = "seagreen" if corrige else "firebrick"

            # Graphviz : les flèches changent selon le bouton sélectionné.

            graphe = '''digraph {
                graph [rankdir=TB, bgcolor="transparent", nodesep=0.25, ranksep=0.55]
                node [shape=box, style="rounded,filled", fontname="Arial", fontcolor="black", fillcolor="white"]

                {rank=same; p2021; p2022; p2023; p2024;}
                {rank=same; o2021; o2022; o2023; o2024;}

                p2021 -> p2022 -> p2023 -> p2024 [style=invis];
                o2021 -> o2022 -> o2023 -> o2024 [style=invis];
            '''

            if corrige:
                graphe += '{rank=same; p2020; p2021;}\n'
                graphe += 'p2020 -> p2021 [style=invis];\n'

            annee_debut = 2020 if corrige else 2021

            for annee in range(annee_debut, 2025):
                graphe += f'p{annee} [label="CNAM {annee}"];\n'

            for annee in range(2021, 2025):
                graphe += f'o{annee} [label="Semaines {annee}"];\n'
                reference = annee - 1 if corrige else annee
                graphe += f'p{reference} -> o{annee} [color="{couleur}", penwidth=2];\n'

            graphe += "}"

            st.graphviz_chart(graphe)

            if corrige:
                st.success("Décalage annuel N-1 réalisé. Date effective de publication encore à vérifier.")
            else:
                st.error("Les prévalences de l'année N n'étaient pas disponibles au moment des prévisions de cette même année.")

            
            st.subheader("Autres sources concernées")

            c1, c2 = st.columns(2)

            c1.markdown("**Données socioprofessionnelles (INSEE)**")
            c1.warning("Recensement publié en 2025, utilisé pour la période 2021–2024.")

            c2.markdown("**Densités de professionnels de santé (Ameli)**")
            c2.warning("Données de 2024 utilisées sur l'ensemble de la période étudiée.")

            st.info("**Impact potentiellement limité :** indicateurs structurels à évolution relativement lente. Impact sur les performances restant à quantifier.")

            st.divider()

            st.subheader("Enseignement méthodologique")

            st.markdown("**Période de référence des données ≠ Date réelle de disponibilité**")

# si besoin pour montrer au jury l'impact d'utilisation des données de 2024 sur l'entraînement, on peut afficher un graphique comparatif des scores RL avec et sans fuite.
            with st.expander("Comparaison des densités Ameli entre 2021 et 2024"):
                image("ameli_2021_2024.png", "Densités de professionnels, Ameli 2021 vs 2024")
                st.caption("Corrélations interannuelles élevées, mais stabilité des valeurs et impact prédictif à confirmer.")

        with tab2c:

            st.subheader("TimeSeriesSplit : lignes ou semaines ?")

            choix = st.radio(
                "Découpage",
                ["TimeSeriesSplit standard", "Plis personnalisés"],
                horizontal=True,
                key="auto_cv"
            )

            personnalise = choix == "Plis personnalisés"

            # 0 = apprentissage ; 1 = validation.
            # Exemple fictif d'un pli.

            grille = pd.DataFrame(
                [["🟩 Train", "🟩 Train", "🟦 Valid", "🟦 Valid"]] * 4,
                index=["Dept. 13", "Dept. 33", "Dept. 59", "Dept. 75"],
                columns=["Semaine 1", "Semaine 2", "Semaine 3", "Semaine 4"]
            )

            if not personnalise:
                grille.iloc[:2, 2] = "🟩 Train"

            st.table(grille)

            st.caption("Exemple pédagogique d'un pli ; pas un découpage réel du dataset.")

            if personnalise:
                st.success("Tous les départements d'une même semaine restent dans le même sous-ensemble. Approche expérimentée pour ElasticNet.")
            else:
                st.warning("Une semaine peut être partagée entre entraînement et validation, même si les lignes sont triées par date.")

        with tab2d:

            st.subheader("Préserver l'indépendance du jeu de test")

            st.markdown("**Démarche réalisée lors du rendu 2**")

            st.graphviz_chart('''digraph {
                graph [bgcolor="transparent"]
                node [shape=box, style="rounded,filled", fontname="Arial"]

                a [label="Jeu de test 2024\\nTous les départements", fillcolor="aliceblue"]

                b [label="Analyse des performances\\nIdentification du seuil de 330 000 habitants", fillcolor="moccasin"]

                c [label="Réévaluation sur le même test\\nExclusion des petits départements", fillcolor="moccasin"]

                a -> b -> c;
                c -> a [color="firebrick", style=dashed, label="Réutilisation"];
            }''')

            c1, c2 = st.columns(2)

            c1.metric("R² — périmètre complet", "0,396")
            c2.metric("R² — périmètre restreint", "0,495")

            st.warning("Résultat exploratoire, et non validation indépendante.")

            st.divider()

            st.markdown("**Démarche recommandée**")

            st.graphviz_chart('''digraph {
                graph [rankdir=LR, bgcolor="transparent"]
                node [shape=box, style="rounded,filled", fillcolor="honeydew", fontname="Arial"]

                a [label="Train\\nEntraînement"]
                b [label="Validation\\nChoix du seuil"]
                c [label="Test\\nÉvaluation finale"]

                a -> b -> c;
            }''')

            st.info("Définir le périmètre d'évaluation avant de consulter les résultats du test.")

    # 3. HARMONISATION

    with tab3:

        st.header("De l'exploration à l'harmonisation")

        choix = st.radio(
            "Version",
            ["Rendu 2", "Rendu 3"],
            horizontal=True,
            key="auto_harmo"
        )

        if choix == "Rendu 2":

            st.graphviz_chart('''digraph {
                graph [bgcolor="transparent"]
                node [shape=box, style="rounded,filled", fillcolor="white", fontname="Arial"]

                base [label="Fichier fusionné commun"]

                a [label="Prétraitement A"];
                b [label="Prétraitement B"];
                c [label="Prétraitement C"];
                d [label="Prétraitement D"];

                m1 [label="Approche A"];
                m2 [label="Approche B"];
                m3 [label="Approche C"];
                m4 [label="Approche D"];

                base -> {a b c d};
                a -> m1;
                b -> m2;
                c -> m3;
                d -> m4;

                fin [label="Comparaison plus délicate", fillcolor="moccasin"]

                {m1 m2 m3 m4} -> fin;
            }''')

            st.info("Exploration parallèle : fichier initial commun et décisions collectives, mais différences dans les lags, les variables, les découpages et l'optimisation.")

        else:

            st.graphviz_chart('''digraph {
                graph [bgcolor="transparent"]
                node [shape=box, style="rounded,filled", fillcolor="white", fontname="Arial"]

                base [label="Merge 3 — prévalences décalées"]

                prep [label="Prétraitement commun\\nCible, variables, lags\\nTrain 2021–2023 / Test 2024", fillcolor="honeydew"]

                rl [label="RL"];
                svm [label="SVMR"];
                dnn [label="DNN"];
                xgb [label="XGBoost"];

                base -> prep;
                prep -> {rl svm dnn xgb};

                reg [label="Comparaison des régressions", fillcolor="honeydew"]
                cls [label="Évaluation de la classification", fillcolor="honeydew"]

                {rl svm dnn} -> reg;
                xgb -> cls;
            }''')

            st.success("Réentraînement final sur un socle commun : comparabilité renforcée pour les modèles de même tâche.")

    # 4. CONCLUSION

    with tab4:

        st.header("Les trois enseignements du projet")

        st.markdown("### 1. Comprendre avant de prédire")
        st.write("Définition métier et pertinence de la variable cible.")

        st.markdown("### 2. Respecter la réalité des données")
        st.write("Qualité, représentativité et disponibilité temporelle.")

        st.markdown("### 3. Harmoniser avant de comparer")
        st.write("Rigueur, comparabilité et reproductibilité.")

        st.info("Au-delà de l'optimisation des algorithmes : améliorer la démarche prédictive.")

# ---------------------------------------------------------------------
elif page == "4. Perspectives":
    st.title("Perspectives")
    st.caption("Toutes les familles de modèles testées plafonnent autour d'un R² de 0,40 sur 2024.")

    tab1, tab2, tab3 = st.tabs([
        "1. Mieux exploiter les données",
        "2. Enrichir les données",
        "3. Vers un usage réel",
    ])

    # 1. MIEUX EXPLOITER LES DONNÉES DISPONIBLES

    with tab1:
        st.header("Prévoir à la semaine ou à la quinzaine ?")

        res = predictions_horizons()

        tous_q = res.dropna(subset=["cible_q"])
        c1, c2 = st.columns(2)
        c1.metric("R² RL t+1, tous départements (2024)",
                  app.scores(res["cible"], res["pred_t1"])["R2"])
        c2.metric("R² RL quinzaine, tous départements (2024)",
                  app.scores(tous_q["cible_q"], tous_q["pred_q"])["R2"])
        st.caption("Le R² de la quinzaine est calculé sur la moyenne observée des semaines "
                   "t+1 et t+2 : les deux R² ne se comparent pas directement. ")

        depts = sorted(res["code_dept"].unique())
        dept = st.selectbox("Département", depts, index=depts.index("38"), key="persp_dept")
        sous = res[res["code_dept"] == dept].reset_index(drop=True)
        sous_q = sous.dropna(subset=["cible_q"])

        r2_t1 = app.scores(sous["cible"], sous["pred_t1"])["R2"]
        r2_q = app.scores(sous_q["cible_q"], sous_q["pred_q"])["R2"]

        # position i = semaine cible t+1 ; la quinzaine (t+1, t+2) est centrée en i + 0,5
        fig, ax = plt.subplots(figsize=(11, 3.5))
        ax.plot(sous.index, sous["cible"], color="dimgray", linewidth=1.5, linestyle="--",
                label="Observé (hebdomadaire)")
        ax.plot(sous.index, sous["pred_t1"], color="tab:blue", linewidth=1.5,
                label=f"RL t+1 (R² = {r2_t1:.2f})")
        ax.plot(sous_q.index + 0.5, sous_q["pred_q"], color="tab:green", linewidth=1.5,
                label=f"RL quinzaine t+1/t+2 (R² = {r2_q:.2f})")
        ax.set_ylabel("Taux pour 100 000 passages")
        ax.set_xticks(sous.index[::4])
        ax.set_xticklabels(sous["date_cible"][::4], rotation=45)
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
        ax.grid(alpha=0.3)
        st.pyplot(fig)

        st.subheader("Des départements inégalement prévisibles")
        c1, c2 = st.columns(2)
        with c1:
            image("persist_vs_saison.jpg", "R² de la persistance contre R² du profil saisonnier, "
                  "par département")
        with c2:
            image("residus.jpg", "Résidus départementaux de la RL par quinzaine")
        st.info("Sur la quinzaine, la région explique ~ 50 % de la variance des biais "
                "départementaux : un modèle mixte peut en tirer parti...")

    # 2. ENRICHIR LES DONNÉES

    with tab2:
        st.header("Des données plus complètes et mieux adaptées à la cible")
        st.markdown("""
#### :green-background[Séries plus longues : saisonnalité mal estimée avec trois années de recul, dont 2021 en période Covid.]
""")
        
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("####    _Pollens (RNSA) : des relevés lacunaires_")
            pol = pollens()
            vides = 100 * pol.isna().sum().sum() / pol.size
            st.metric("Cases vides (jour x site)", f"{vides:.0f} %")
            st.dataframe(pol.style.highlight_null(props="background-color: #f4cccc")
                         .format(precision=2, na_rep=""), height=400)
            st.caption("Relevés journaliers 2022, dix sites. Cases rouges : pas de mesure.")

        with c2:
            st.markdown("####    _Calendrier scolaire <=> régionalité_")
            image("scolaire.jpg", "Zones de vacances scolaires A, B et C")
        st.markdown("""
#### :yellow-background[Désenrichir ? Une sélection _backward_ garde sa performance avec 22 variables sur 43 !]
""")

    # 3. RAPPROCHER LA PRÉVISION D'UN USAGE RÉEL

    with tab3:
        st.header("Prévoir avec les données réellement disponibles")

        st.graphviz_chart('''digraph {
            graph [rankdir=LR, bgcolor="transparent"]
            node [shape=box, style="rounded,filled", fontname="Arial", fillcolor="white"]

            t [label="Semaine t\\nobservée"]
            p [label="Publication des données\\nen cours de semaine t+1", fillcolor="moccasin"]
            t1 [label="Semaine t+1\\ndéjà entamée"]
            t2 [label="Semaine t+2\\nhorizon utile ?", fillcolor="honeydew"]

            t -> p -> t1 -> t2;
        }''')

        st.warning("Nos modèles supposent la semaine t connue immédiatement. Le point OSCOUR "
                   "du 09/04/2024 porte sur la semaine du 1er au 7 avril : une prévision "
                   "utile doit viser t+2 ou la quinzaine, avec des prévisions météo.")

        c1, c2 = st.columns(2)
        c1.markdown("**Autres pathologies**")
        c1.write("Asthme et bronchiolite sont plus réguliers : même pipeline, par classe d'âge.")
        c2.markdown("**Prédire les variations**")
        c2.write("Prévoir les hausses et les baisses plutôt que le niveau, déjà bien capté "
                 "par la persistance - ou EN PLUS du niveau en combinant SVMR & XGBoost.")

        st.info("Les gains viendront probablement de données plus adaptées "
                "et plus proches d'une formulation fidèle à l'usage réel.")
