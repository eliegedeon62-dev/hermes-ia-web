import streamlit as st

st.set_page_config(
    page_title="Hermes IA",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
        max-width: 1140px;
    }
    .hermes-header {
        background: #151922;
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 10px;
        padding: 1rem 1.3rem;
        margin-bottom: 1rem;
    }
    .hermes-header h1 {
        font-size: 1.45rem;
        margin: 0 0 0.2rem 0;
        color: #f3f6fc;
    }
    .hermes-header p {
        margin: 0;
        color: #b2bdd4;
        font-size: 0.98rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- BARRE LAT?RALE (Moteur, consentements, acc?s actif repli?) ---
with st.sidebar:
    st.markdown("### Hermes IA")
    moteur = st.radio(
        "Moteur IA",
        ["Local (Hors ligne - Ollama)", "Cloud (Consentement requis)"],
    )
    if moteur.startswith("Cloud"):
        st.checkbox("Autoriser l'envoi du texte extrait vers le Cloud", value=True)
    st.checkbox("Autoriser les actions sur les fichiers", value=True)

    st.divider()
    with st.expander("Acc?s actif et dossiers", expanded=False):
        st.caption("P?rim?tre actif (9 949 ?l?ments)")
        for nom_dossier in ["Documents", "Bureau", "Images", "T?l?chargements"]:
            st.write(f"? {nom_dossier}")

    st.button("Actualiser l'index", use_container_width=True)

# --- EN-T?TE & ACCUEIL ---
st.markdown(
    """
    <div class="hermes-header">
        <h1>Hermes IA</h1>
        <p>Hermes IA, salut, comment je peux vous aider ?</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- RECHERCHE PAR NOM (SANS CHEMIN) ---
recherche = st.text_input(
    "Rechercher un fichier ou document par nom",
    placeholder="Ex : cours analyse, facture, TP bash, photo...",
)
if recherche:
    st.caption(f"Filtre actif sur le nom : ? {recherche} ?")

# --- FONCTIONNALIT?S PRINCIPALES ---
onglet_docs, onglet_lecture, onglet_orga, onglet_photos = st.tabs(
    ["Documents & Ouvrir", "R?sumer & Questions", "Organisation & Nettoyage", "Photos & Journal"]
)

with onglet_docs:
    noms_fichiers = [
        "COURS ANALYSE SGI1 Version 1.pdf",
        "TP_Unix_Bash_Simulation.pdf",
        "Etude_Cas_DHL_Express.pdf",
        "Notes_Algebre_Lineaire.docx",
    ]
    if recherche:
        noms_filtres = [n for n in noms_fichiers if recherche.lower() in n.lower()]
    else:
        noms_filtres = noms_fichiers

    selection = st.selectbox("Fichiers trouv?s (par nom)", noms_filtres if noms_filtres else ["Aucun r?sultat"])
    c1, c2 = st.columns([1, 3])
    with c1:
        st.button("Ouvrir", type="primary", use_container_width=True)
    with c2:
        st.caption(f"?l?ment s?lectionn? : {selection}")

with onglet_lecture:
    doc_pdf = st.selectbox(
        "Document PDF",
        [
            "COURS ANALYSE SGI1 Version 1.pdf",
            "TP_Unix_Bash_Simulation.pdf",
            "Etude_Cas_DHL_Express.pdf",
        ],
    )
    sous_res, sous_qa = st.tabs(["R?sumer / Expliquer", "Questions Docs"])

    with sous_res:
        with st.expander("Plage de pages et limite (mode l?ger)", expanded=False):
            p_deb = st.number_input("Page d?but", min_value=1, value=1)
            p_fin = st.number_input("Page fin", min_value=1, value=15)
            max_car = st.number_input("Limite caract?res", min_value=2000, value=24000, step=2000)
        point_cle = st.text_input("Point ou notion ? approfondir (optionnel)", placeholder="Ex : injection, surjective, limite...")
        st.button("R?sumer ce document", type="primary")
        st.button("Approfondir et expliquer")

    with sous_qa:
        with st.expander("Indexation locale SQLite (nomic-embed-text)", expanded=False):
            q_deb = st.number_input("D?but indexation", min_value=1, value=1)
            q_fin = st.number_input("Fin indexation", min_value=1, value=17)
            st.button("Indexer ce PDF")
        question = st.text_input("Question sur les documents index?s", placeholder="Ex : c'est quoi l'injection ?")
        st.button("Poser la question", type="primary")

with onglet_orga:
    st.button("Annuler la derni?re op?ration")
    sub1, sub2, sub3 = st.tabs(["D?placer / Renommer", "Rangement en bloc", "Doublons"])
    with sub1:
        st.selectbox("Fichier cible", ["COURS ANALYSE SGI1 Version 1.pdf", "Notes_Algebre_Lineaire.docx"])
        st.text_input("Nouveau nom", placeholder="Laisser vide pour garder le nom actuel")
        st.selectbox("Destination (nom)", ["Documents", "Bureau", "T?l?chargements"])
        st.button("Appliquer")
    with sub2:
        st.selectbox("Source ? trier (nom)", ["T?l?chargements", "Bureau"])
        st.button("Pr?parer le rangement en bloc")
    with sub3:
        st.button("Rechercher les doublons")

with onglet_photos:
    st.text_input("Rechercher une photo par nom ou th?me", placeholder="Ex : sch?ma, re?u, capture...")
    st.button("Indexer les photos")
    st.divider()
    st.caption("Journal r?cent et corbeille")
    st.write("Aucune op?ration r?cente enregistr?e dans cette session.")
