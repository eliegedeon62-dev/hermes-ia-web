import os
import streamlit as st

def _cle_api_serveur() -> str:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()

import io
import base64
# -*- coding: utf-8 -*-
from datetime import datetime
from pathlib import Path
import json
import os
import re
import sqlite3
from outils_hermes import (
    analyser_et_executer_action_cloud,
    detecter_et_memoriser_discret,
    enregistrer_memoire_regle,
    executer_outil_cloud,
    extraire_texte_fichier_autonome,
    init_memoire_table,
    recuperer_memoire_active,
    renommer_fichier_securise,
    trouver_fichiers_sur_pc,
)

import numpy as np
import requests
import streamlit as st

import streamlit.components.v1 as _components

def _hermes_scroll_bas():
    # HERMES_AUTO_SCROLL_V4
    st.markdown('<div id="hermes-bas-chat" style="height:120px;"></div>', unsafe_allow_html=True)
    _components.html(
        """
        <script>
        (function() {
            function scrollDown() {
                try {
                    const pdoc = window.parent.document;
                    const msgs = pdoc.querySelectorAll('[data-testid="stChatMessage"]');
                    const lastMsg = msgs.length ? msgs[msgs.length - 1] : null;
                    const anchor = pdoc.getElementById('hermes-bas-chat');

                    if (lastMsg) {
                        lastMsg.style.scrollMarginBottom = '140px';
                        lastMsg.scrollIntoView({ behavior: 'auto', block: 'nearest' });
                    }
                    if (anchor) {
                        anchor.scrollIntoView({ behavior: 'auto', block: 'end' });
                    }

                    const containers = [
                        pdoc.querySelector('section.main'),
                        pdoc.querySelector('[data-testid="stAppViewContainer"]'),
                        pdoc.scrollingElement
                    ].filter(Boolean);

                    for (const el of containers) {
                        if (el.scrollHeight > el.clientHeight) {
                            el.scrollTop = el.scrollHeight;
                        }
                    }
                    if (window.parent) {
                        window.parent.scrollTo(0, pdoc.body.scrollHeight);
                    }
                } catch (e) {}
            }
            scrollDown();
            setTimeout(scrollDown, 150);
            setTimeout(scrollDown, 400);
            setTimeout(scrollDown, 800);
        })();
        </script>
        """,
        height=0,
        width=0,
    )



MODELE_LOCAL = "llama3.2:latest"
MODELE_EMBED = "nomic-embed-text"
OLLAMA_BASE = "http://localhost:11434"
OLLAMA_EMBED_URL = f"{OLLAMA_BASE}/api/embeddings"

MODELE_CLOUD = "gemini-flash-lite-latest"

DB_PATH = Path(r"C:\AgentIA\hermes_rag.sqlite")

CONFIG_PATH = Path(r"C:\AgentIA\config_hermes.json")

MESSAGE_ACCUEIL = "Bonjour, je suis Hermes. Comment puis-je t'aider aujourd'hui ?"

EXTENSIONS_IMG = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}

APP_VERSION = "1.0"

PERSONA_HERMES = "Tu es Hermes, un assistant IA local utile, clair, concis et bienveillant."

OLLAMA_GENERATE_URL = f"{OLLAMA_BASE}/api/generate"

def charger_config() -> dict:
    if CONFIG_PATH.exists():
        try:
            return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def sauvegarder_config(cfg: dict) -> None:
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


def obtenir_embedding_local(texte: str) -> np.ndarray:
    embed_url = f"{OLLAMA_BASE}/api/embed"
    r = requests.post(embed_url, json={"model": MODELE_EMBED, "input": texte}, timeout=120)
    if r.status_code == 404:
        r = requests.post(OLLAMA_EMBED_URL, json={"model": MODELE_EMBED, "prompt": texte}, timeout=120)
    r.raise_for_status()
    data = r.json()
    emb = None
    if isinstance(data.get("embeddings"), list) and data["embeddings"]:
        emb = data["embeddings"][0]
    elif isinstance(data.get("embedding"), list):
        emb = data.get("embedding")
    if not isinstance(emb, list) or not emb:
        raise ValueError("Embedding vide renvoyé par Ollama (vérifiez : ollama pull nomic-embed-text).")
    return np.asarray(emb, dtype=np.float32)


def similarite_cosinus_np(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def generer_texte_local(prompt: str, modele: str = MODELE_LOCAL) -> str:
    instruction_locale = PERSONA_HERMES + "\n\n"
    plein = instruction_locale + prompt
    prompt_court = plein if len(plein) <= 9000 else (plein[:4000] + "\n...\n" + plein[-4900:])
    r = requests.post(
        OLLAMA_GENERATE_URL,
        json={
            "model": modele,
            "prompt": prompt_court,
            "stream": False,
            "keep_alive": "15m",
            "options": {
                "num_ctx": 4096,
                "num_predict": 500,
                "temperature": 0.2,
            },
        },
        timeout=120,
    )
    r.raise_for_status()
    return str(r.json().get("response", "")).strip()


def liberer_memoire_ollama(modele: str = MODELE_LOCAL) -> str:
    r = requests.post(
        OLLAMA_GENERATE_URL,
        json={"model": modele, "prompt": "", "stream": False, "keep_alive": 0},
        timeout=15,
    )
    r.raise_for_status()
    return f"Mémoire libérée pour {modele}."



def rechercher_documents_multi(conn_db: sqlite3.Connection, requete: str, max_fichiers: int = 8) -> list[tuple[str, str]]:
    mots = [
        m.lower() for m in re.findall(r"[\wÀ-ÿ_-]{3,}", requete or "")
        if m.lower() not in {"trouve", "cherche", "document", "fichier", "cours", "avec", "pour", "les", "des", "une", "sur", "dans", "qui", "est", "que", "moi", "mon", "mes"}
    ]
    if not mots:
        mots = [requete.strip()] if (requete or "").strip() else []
    if not mots:
        return []

    clauses = []
    params: list[str] = []
    for mot in mots[:8]:
        motif = f"%{mot}%"
        clauses.append("(chemin_fichier LIKE ? OR contenu LIKE ?)")
        params.extend([motif, motif])

    sql = (
        "SELECT chemin_fichier, contenu, "
        + " + ".join(["(CASE WHEN chemin_fichier LIKE ? OR contenu LIKE ? THEN 1 ELSE 0 END)"] * len(mots[:8]))
        + " AS score "
        "FROM index_rag WHERE " + " OR ".join(clauses) + " "
        "ORDER BY score DESC, id DESC LIMIT 120"
    )
    score_params: list[str] = []
    for mot in mots[:8]:
        motif = f"%{mot}%"
        score_params.extend([motif, motif])

    rows = conn_db.execute(sql, score_params + params).fetchall()
    resultats_par_fichier: dict[str, str] = {}
    for chemin, contenu, _score in rows:
        if not chemin:
            continue
        if chemin not in resultats_par_fichier:
            extrait = " ".join((contenu or "").split())[:220]
            resultats_par_fichier[chemin] = extrait
        if len(resultats_par_fichier) >= max_fichiers:
            break
    return list(resultats_par_fichier.items())


def executer_outil_cloud(conn_db: sqlite3.Connection, nom_outil: str, argument: str = "") -> str:
    outil = (nom_outil or "").strip().lower()
    arg = (argument or "").strip()

    if outil == "nouvelle_conversation":
        st.session_state.conv_id = None
        st.session_state.forcer_nouvelle_conv = True
        st.session_state.messages = [{"role": "assistant", "content": MESSAGE_ACCUEIL}]
        if "select_conv_recente" in st.session_state:
            del st.session_state["select_conv_recente"]
        return "Nouvelle conversation preparee."

    if outil == "memoriser_regle":
        if not arg:
            return "Aucune regle fournie a memoriser."
        ok = enregistrer_memoire_regle(conn_db, arg, mode_origine="Cloud")
        return f"Regle memorisee : {arg}" if ok else "Impossible d'enregistrer cette regle."

    if outil == "rechercher_fichier":
        if not arg:
            return "Precise un mot-cle ou un nom de fichier a rechercher."
        try:
            docs = rechercher_documents_multi(conn_db, arg, max_fichiers=8)
            if not docs:
                return f"Aucun fichier indexe ne correspond a '{arg}'."
            lignes_res = [f"Documents trouves ({len(docs)}) :"]
            for chemin, extrait in docs:
                if extrait:
                    lignes_res.append(f"- {chemin} - extrait : {extrait}")
                else:
                    lignes_res.append(f"- {chemin}")
            return "\n".join(lignes_res)
        except Exception as exc:
            return f"Erreur lors de la recherche : {exc}"

    return f"Action non autorisee ou inconnue : {outil}"


def analyser_et_executer_action_cloud(conn_db: sqlite3.Connection, texte_reponse: str) -> tuple[bool, str]:
    # Attend une ligne commen?ant par ACTION: nom_outil | argument
    for ligne in (texte_reponse or "").splitlines():
        s = ligne.strip()
        if s.upper().startswith("ACTION:"):
            contenu_action = s.split(":", 1)[1].strip()
            if "|" in contenu_action:
                nom_outil, argument = contenu_action.split("|", 1)
            else:
                nom_outil, argument = contenu_action, ""
            resultat = executer_outil_cloud(conn_db, nom_outil, argument)
            return True, resultat
    return False, texte_reponse


import re as _re_sec

def _nettoyer_erreur_api(msg: str) -> str:
    return _re_sec.sub(r"([?&]key=)[^&\s]+", r"\1[MASQUEE]", str(msg))

def generer_texte_cloud(prompt: str, api_key: str, modele: str = MODELE_CLOUD, image_pil=None) -> str:
    cle = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not cle:
        raise RuntimeError("Renseigne ta clé API Gemini dans le volet latéral pour utiliser le mode Cloud.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{modele}:generateContent?key={cle}"
    prefixe_cloud = PERSONA_HERMES + " (mode Cloud via Gemini.)\n\n"
    prompt_cloud = prefixe_cloud + str(prompt)
    parties_cloud = [{"text": prompt_cloud}]
    if image_pil is not None:
        buf_img = io.BytesIO()
        img_rgb = image_pil.convert("RGB")
        img_rgb.save(buf_img, format="JPEG", quality=88)
        b64_img = base64.b64encode(buf_img.getvalue()).decode("ascii")
        parties_cloud.append(
            {
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": b64_img,
                }
            }
        )
    payload = {"contents": [{"parts": parties_cloud}]}
    r = requests.post(url, json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()
    candidats = data.get("candidates", [])
    if candidats:
        parts = candidats[0].get("content", {}).get("parts", [])
        if parts and "text" in parts[0]:
            return str(parts[0]["text"]).strip()
    return ""


def lire_presse_papier_windows() -> str:
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        contenu = root.clipboard_get()
        root.destroy()
        return str(contenu or "").strip()
    except Exception:
        return ""


def verifier_et_formater_reponse_pdf(reponse: str, texte_source: str, pages_valides: list[int] | None = None) -> str:
    pages_citees = [int(x) for x in re.findall(r"(?i)\bpage\s*(\d+)\b", reponse)]
    pages_ok = True
    if pages_valides and pages_citees:
        pages_ok = all(pg in pages_valides for pg in pages_citees)

    mots_rep = {
        m.lower()
        for m in re.findall(r"[A-Za-zÀ-ÿ]{5,}", reponse)
        if m.lower() not in {"document", "extrait", "résumé", "réponse", "selon", "texte", "pages", "source"}
    }
    source_lower = (texte_source or "").lower()
    if mots_rep and source_lower:
        taux_ancrage = sum(1 for m in mots_rep if m in source_lower) / len(mots_rep)
    else:
        taux_ancrage = 0.0

    if not pages_citees:
        pages_info = f"Pages consultées : {', '.join(str(p) for p in pages_valides[:5])}" if pages_valides else "Référence documentaire générale"
        reponse_formatee = f"{reponse}\n\n> {pages_info}"
    else:
        reponse_formatee = reponse

    if pages_ok and taux_ancrage >= 0.35 and pages_citees:
        badge = "Confiance : Haute (ancrage vérifié et pages citées)"
    elif taux_ancrage >= 0.15 or pages_ok:
        badge = "Confiance : Moyenne (vérification partielle dans l'extrait)"
    else:
        badge = "Confiance : Faible (peu de termes retrouvés directement dans l'extrait)"

    return f"{reponse_formatee}\n\n`{badge}`"


def construire_historique(messages, max_msgs=6, max_chars=1600):
    prec = [m for m in messages[:-1] if m.get("content") and m.get("content") != MESSAGE_ACCUEIL]
    lignes = []
    for m in prec[-max_msgs:]:
        est_user = m.get("role") == "user"
        txt = " ".join(str(m["content"]).split())
        txt = txt[:260] if est_user else txt[:380]
        lignes.append(("Utilisateur : " if est_user else "Assistant : ") + txt)
    return chr(10).join(lignes)[-max_chars:]


def init_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks_pdf (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fichier_nom TEXT NOT NULL,
            page INTEGER NOT NULL,
            contenu TEXT NOT NULL,
            embedding_json TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS journal_actions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            action TEXT NOT NULL,
            source_path TEXT,
            dest_path TEXT,
            meta_json TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            titre TEXT NOT NULL,
            messages_json TEXT NOT NULL,
            date_maj TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def sauvegarder_conversation(conn: sqlite3.Connection, conv_id: int | None, messages: list[dict]) -> int:
    user_msgs = [m["content"].strip() for m in messages if m.get("role") == "user" and m.get("content", "").strip()]
    if not user_msgs:
        return conv_id or 0
    titre = user_msgs[0][:48] + ("..." if len(user_msgs[0]) > 48 else "")
    maintenant = datetime.now().isoformat(timespec="seconds")
    payload = json.dumps(messages, ensure_ascii=False)

    if conv_id:
        conn.execute(
            "UPDATE conversations SET titre = ?, messages_json = ?, date_maj = ? WHERE id = ?",
            (titre, payload, maintenant, conv_id),
        )
        conn.commit()
        return conv_id
    cur = conn.execute(
        "INSERT INTO conversations (titre, messages_json, date_maj) VALUES (?, ?, ?)",
        (titre, payload, maintenant),
    )
    conn.commit()
    return int(cur.lastrowid)


def lister_conversations(conn: sqlite3.Connection, limite: int = 15) -> list[tuple[int, str, str]]:
    return conn.execute(
        "SELECT id, titre, date_maj FROM conversations ORDER BY id DESC LIMIT ?",
        (limite,),
    ).fetchall()


def supprimer_conversation(conn: sqlite3.Connection, conv_id: int) -> None:
    if not conv_id:
        return
    conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
    conn.commit()


def effacer_toutes_conversations(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM conversations")
    conn.commit()


def charger_conversation_par_id(conn: sqlite3.Connection, conv_id: int) -> list[dict] | None:
    row = conn.execute("SELECT messages_json FROM conversations WHERE id = ?", (conv_id,)).fetchone()
    if not row:
        return None
    try:
        data = json.loads(row[0])
        return data if isinstance(data, list) and data else None
    except Exception:
        return None


def dossiers_surveilles() -> list[Path]:
    dossiers = []
    for nom in ["Documents", "Desktop", "Pictures", "Downloads"]:
        p_od = Path.home() / "OneDrive" / nom
        p_std = Path.home() / nom
        if p_od.exists():
            dossiers.append(p_od)
        elif p_std.exists():
            dossiers.append(p_std)
    return dossiers


def scanner_fichiers_rapide(max_items: int = 12000) -> list[str]:
    resultats = []
    for base in dossiers_surveilles():
        try:
            for root, _, files in os.walk(base):
                for fname in files:
                    resultats.append(os.path.join(root, fname))
                    if len(resultats) >= max_items:
                        return resultats
        except OSError:
            continue
    return resultats


def ouvrir_fichier_systeme(chemin: str) -> None:
    p = Path(chemin)
    if not p.exists():
        raise FileNotFoundError(f"Fichier introuvable : {p.name}")
    os.startfile(str(p))


def extraire_texte_pdf_pages(chemin_pdf: str, page_debut: int = 1, page_fin: int = 15, max_chars: int = 24000) -> list[tuple[int, str]]:
    try:
        from pypdf import PdfReader
    except ImportError:
        try:
            from PyPDF2 import PdfReader
        except ImportError as exc:
            raise RuntimeError("Installez pypdf (pip install pypdf) pour lire les PDF.") from exc

    reader = PdfReader(chemin_pdf)
    total = len(reader.pages)
    debut = max(1, min(page_debut, total)) if total > 0 else 1
    fin = max(debut, min(page_fin, total)) if total > 0 else 1

    pages_extraites = []
    cumul = 0
    for num_page in range(debut, fin + 1):
        txt_page = (reader.pages[num_page - 1].extract_text() or "").strip()
        if txt_page:
            reste = max_chars - cumul
            if reste <= 0:
                break
            extrait = txt_page[:reste]
            pages_extraites.append((num_page, extrait))
            cumul += len(extrait)
    return pages_extraites


def construire_contexte_rapide_pdf(chemin_pdf: str, page_debut: int, page_fin: int, max_chars: int) -> tuple[str, list[int]]:
    try:
        pages = extraire_texte_pdf_pages(chemin_pdf, int(page_debut), int(page_fin), int(max_chars))
        if not pages:
            return "", []
        nums = [pg for pg, _ in pages]
        return "\n\n".join(f"[Page {pg}] {tx}" for pg, tx in pages), nums
    except Exception:
        return "", []


def indexer_pdf_sqlite(conn: sqlite3.Connection, chemin_pdf: str, page_debut: int, page_fin: int) -> int:
    nom_pdf = Path(chemin_pdf).name
    pages = extraire_texte_pdf_pages(chemin_pdf, page_debut, page_fin, max_chars=80000)
    conn.execute("DELETE FROM chunks_pdf WHERE fichier_nom = ?", (nom_pdf,))
    ajoutes = 0
    for num_page, texte in pages:
        morceaux = [texte[i : i + 900] for i in range(0, len(texte), 750)]
        for morceau in morceaux:
            morceau_clean = morceau.strip()
            if len(morceau_clean) < 25:
                continue
            emb = obtenir_embedding_local(morceau_clean)
            conn.execute(
                "INSERT INTO chunks_pdf (fichier_nom, page, contenu, embedding_json) VALUES (?, ?, ?, ?)",
                (nom_pdf, num_page, morceau_clean, json.dumps(emb.tolist())),
            )
            ajoutes += 1
    conn.commit()
    return ajoutes


st.set_page_config(page_icon="hermes.ico", 
    page_title="Hermes IA",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown("""
<style>
/* HERMES_FUSION_MP */
[data-testid="stApp"],
[data-testid="stAppViewContainer"],
section.main,
[data-testid="stAppViewContainer"] > .main {
    background:
        radial-gradient(ellipse 40% 70% at 0% 50%, rgba(56, 189, 248, 0.22), rgba(16, 185, 129, 0.10) 45%, transparent 75%),
        radial-gradient(ellipse 40% 70% at 100% 50%, rgba(129, 140, 248, 0.22), rgba(45, 212, 191, 0.10) 45%, transparent 75%),
        #0e1117 !important;
}
[data-testid="stHeader"] {
    background: transparent !important;
}
.block-container,
section.main .block-container,
[data-testid="stMainBlockContainer"] {
    padding-bottom: 11rem !important;
}
[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stChatInput"],
.stChatInput {
    position: fixed !important;
    bottom: 1.1rem !important;
    left: 17.5rem !important;
    right: 1.5rem !important;
    width: auto !important;
    max-width: 920px !important;
    margin-left: auto !important;
    margin-right: auto !important;
    transform: none !important;
    z-index: 9999 !important;
    background: transparent !important;
}
[data-testid="stChatInput"] > div,
.stChatInput > div {
    background-color: #161b22 !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    border-radius: 16px !important;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.65) !important;
}
@media (max-width: 900px) {
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stChatInput"],
    .stChatInput {
        left: 1rem !important;
        right: 1rem !important;
        bottom: 0.9rem !important;
    }
}
</style>
""", unsafe_allow_html=True)



st.markdown("""
<style>
    /* HERMES_CHAT_INPUT_FIXE */
    .block-container,
    section.main .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-bottom: 11rem !important;
    }
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stChatInput"],
    .stChatInput {
        position: fixed !important;
        bottom: 1.1rem !important;
        left: 16.5rem !important;
        right: 1.5rem !important;
        width: auto !important;
        max-width: 920px !important;
        margin-left: auto !important;
        margin-right: auto !important;
        transform: none !important;
        z-index: 9999 !important;
        background: transparent !important;
    }
    [data-testid="stChatInput"] > div,
    .stChatInput > div {
        background-color: #161b22 !important;
        border: 1px solid rgba(255, 255, 255, 0.16) !important;
        border-radius: 16px !important;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.65) !important;
    }
    @media (max-width: 900px) {
        [data-testid="stBottom"],
        [data-testid="stBottom"] > div,
        [data-testid="stChatInput"],
        .stChatInput {
            left: 1rem !important;
            right: 1rem !important;
            bottom: 0.9rem !important;
        }
    }
</style>
""", unsafe_allow_html=True)


st.markdown('''
<style>
    /* HERMES_STYLE_LEGER */
    .block-container {
        max-width: 960px;
        padding-top: 1.5rem;
        padding-bottom: 3.5rem;
    }
    [data-testid="stSidebar"] {
        background-color: #11151c;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    [data-testid="stChatMessage"] {
        background-color: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 16px;
        padding: 0.7rem 1rem;
        margin-bottom: 0.75rem;
    }
    [data-testid="stChatInput"] textarea {
        border-radius: 14px !important;
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.14);
        background-color: rgba(255, 255, 255, 0.03);
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: rgba(138, 180, 248, 0.65);
        background-color: rgba(138, 180, 248, 0.08);
    }
    .stTextInput input, .stTextArea textarea {
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    button[data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding-left: 14px;
        padding-right: 14px;
    }
</style>
''', unsafe_allow_html=True)


st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    section[data-testid="stSidebar"] {
        background-color: #151922;
        border-right: 1px solid rgba(255, 255, 255, 0.06);
    }
    .hermes-header {
        background: #151922;
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 10px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 1rem;
    }
    .hermes-header h1 {
        font-size: 1.5rem;
        margin: 0 0 0.3rem 0;
        color: #F0F6FC;
    }
    .hermes-header p {
        margin: 0;
        color: #8B949E;
        font-size: 1rem;
    }
    .stButton > button[kind="primary"] {
        background-color: #238636;
        border-color: #238636;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

conn_db = init_db(DB_PATH)
cfg_utilisateur = charger_config()

if "conv_id" not in st.session_state:
    st.session_state.conv_id = None
if "forcer_nouvelle_conv" not in st.session_state:
    st.session_state.forcer_nouvelle_conv = False

if "messages" not in st.session_state:
    historique_init = lister_conversations(conn_db, limite=1)
    if historique_init:
        dernier_id, _, _ = historique_init[0]
        msgs_charges = charger_conversation_par_id(conn_db, dernier_id)
        if msgs_charges:
            st.session_state.conv_id = dernier_id
            st.session_state.messages = msgs_charges
        else:
            st.session_state.messages = [{"role": "assistant", "content": MESSAGE_ACCUEIL}]
    else:
        st.session_state.messages = [{"role": "assistant", "content": MESSAGE_ACCUEIL}]

if "resumes_session" not in st.session_state:
    st.session_state.resumes_session = {}

if "scan_token" not in st.session_state:
    st.session_state.scan_token = 0


@st.cache_data(show_spinner=False)
def charger_index_fichiers(token: int) -> list[str]:
    return scanner_fichiers_rapide()


fichiers_trouves = charger_index_fichiers(st.session_state.scan_token)
mapping_noms: dict[str, str] = {}
for chemin_str in fichiers_trouves:
    nom_f = Path(chemin_str).name
    if nom_f not in mapping_noms:
        mapping_noms[nom_f] = chemin_str

noms_disponibles = sorted(mapping_noms.keys())
pdfs_disponibles = [n for n in noms_disponibles if Path(n).suffix.lower() == ".pdf"]
photos_disponibles = [n for n in noms_disponibles if Path(n).suffix.lower() in EXTENSIONS_IMG]

with st.sidebar:
    st.markdown(f"## Hermes IA `v{APP_VERSION}`")
    st.caption("Assistant local pour ton PC")

    if st.button("Nouvelle conversation", use_container_width=True):
        st.session_state.conv_id = None
        st.session_state.forcer_nouvelle_conv = True
        st.session_state.messages = [{"role": "assistant", "content": MESSAGE_ACCUEIL}]
        if "select_conv_recente" in st.session_state:
            del st.session_state["select_conv_recente"]
        st.rerun()
    convs_dispo = lister_conversations(conn_db, limite=12)
    if convs_dispo:
        options_conv = {f"{titre} ({maj[:10]})": cid for cid, titre, maj in convs_dispo}
        labels_conv = list(options_conv.keys())
        index_courant = 0
        for idx, cid in enumerate(options_conv.values()):
            if cid == st.session_state.conv_id:
                index_courant = idx
                break
        choix_conv = st.selectbox("Conversations récentes", labels_conv, index=index_courant)
        cid_choisi = options_conv[choix_conv]
        if not st.session_state.get('forcer_nouvelle_conv') and cid_choisi != st.session_state.conv_id:
            msgs_c = charger_conversation_par_id(conn_db, cid_choisi)
            if msgs_c:
                st.session_state.conv_id = cid_choisi
                st.session_state.messages = msgs_c
                st.rerun()
        col_suppr1, col_suppr2 = st.columns(2)
        with col_suppr1:
            if st.button("Effacer conv.", use_container_width=True, key="btn_suppr_conv_courante"):
                cible_suppr = st.session_state.conv_id or cid_choisi
                if cible_suppr:
                    supprimer_conversation(conn_db, int(cible_suppr))
                st.session_state.conv_id = None
                st.session_state.forcer_nouvelle_conv = True
                st.session_state.messages = [{"role": "assistant", "content": MESSAGE_ACCUEIL}]
                if "select_conv_recente" in st.session_state:
                    del st.session_state["select_conv_recente"]
                st.rerun()
        with col_suppr2:
            if st.button("Tout effacer", use_container_width=True, key="btn_suppr_toutes_convs"):
                st.session_state["confirmer_effacer_tout"] = True

        if st.session_state.get("confirmer_effacer_tout"):
            st.warning("Supprimer définitivement toutes les conversations ?")
            c_ok, c_no = st.columns(2)
            with c_ok:
                if st.button("Confirmer", use_container_width=True, type="primary", key="btn_conf_tout"):
                    effacer_toutes_conversations(conn_db)
                    st.session_state["confirmer_effacer_tout"] = False
                    st.session_state.conv_id = None
                    st.session_state.forcer_nouvelle_conv = True
                    st.session_state.messages = [{"role": "assistant", "content": MESSAGE_ACCUEIL}]
                    if "select_conv_recente" in st.session_state:
                        del st.session_state["select_conv_recente"]
                    st.rerun()
            with c_no:
                if st.button("Annuler", use_container_width=True, key="btn_annul_tout"):
                    st.session_state["confirmer_effacer_tout"] = False
                    st.rerun()

    st.divider()

    mode_choisi = st.radio(
        "Mode de fonctionnement",
        ["Cloud (Consentement requis)", "Local (Hors ligne - Ollama)"],
    )
    utiliser_cloud = mode_choisi.startswith("Cloud")
    autoriser_cloud = True
    cle_api_saisie = cfg_utilisateur.get("gemini_api_key", os.environ.get("GEMINI_API_KEY", ""))

    if utiliser_cloud:
        autoriser_cloud = st.checkbox("Autoriser l'envoi du texte extrait vers le Cloud", value=True)
        nouvelle_cle = st.text_input(
            "Clé API Gemini personnelle",
            value=cle_api_saisie,
            type="password",
            placeholder="AIza...",
        )
        if nouvelle_cle != cle_api_saisie:
            cfg_utilisateur["gemini_api_key"] = nouvelle_cle.strip()
            sauvegarder_config(cfg_utilisateur)
            cle_api_saisie = nouvelle_cle.strip()

    autoriser_actions = st.checkbox("Autoriser les actions sur les fichiers", value=True)

    st.divider()
    with st.expander("Accès actif et dossiers", expanded=False):
        st.caption(f"Périmètre actif ({len(fichiers_trouves)} fichiers)")
        for d in dossiers_surveilles():
            libelle = (
                "Bureau"
                if d.name.lower() == "desktop"
                else (
                    "Images"
                    if d.name.lower() == "pictures"
                    else ("Téléchargements" if d.name.lower() == "downloads" else d.name)
                )
            )
            st.write(f"- {libelle}")

    if st.button("Actualiser l'index", use_container_width=True):
        st.session_state.scan_token += 1
        charger_index_fichiers.clear()
        st.rerun()

    if not utiliser_cloud and st.button("Libérer mémoire Ollama", use_container_width=True):
        try:
            st.success(liberer_memoire_ollama(MODELE_LOCAL))
        except Exception as exc:
            st.error(f"Impossible de libérer Ollama : {exc}")

    if st.button("Annuler la dernière action", use_container_width=True):
        if not autoriser_actions:
            st.warning("Active d'abord l'autorisation des actions sur les fichiers.")
        else:
            last = conn_db.execute(
                "SELECT id, action, source_path, dest_path FROM journal_actions ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if not last:
                st.info("Aucune action enregistrée à annuler.")
            else:
                act_id, act_nom, src_p, dst_p = last
                try:
                    if act_nom == "deplacer" and src_p and dst_p and Path(dst_p).exists() and not Path(src_p).exists():
                        os.replace(dst_p, src_p)
                        conn_db.execute("DELETE FROM journal_actions WHERE id = ?", (act_id,))
                        conn_db.commit()
                        st.session_state.scan_token += 1
                        charger_index_fichiers.clear()
                        st.success(f"Déplacement annulé pour {Path(src_p).name}.")
                    else:
                        st.info("Action non réversible automatiquement.")
                except Exception as exc:
                    st.error(f"Impossible d'annuler : {exc}")

st.markdown(
    """
    <div class="hermes-header">
        <h1>Hermes IA</h1>
        <p>Hermes IA, salut, comment je peux vous aider ?</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.session_state.conv_id:
    row_date = conn_db.execute("SELECT date_maj FROM conversations WHERE id = ?", (st.session_state.conv_id,)).fetchone()
    if row_date and row_date[0]:
        try:
            ecart_jours = (datetime.now() - datetime.fromisoformat(row_date[0])).total_seconds() / 86400.0
            if ecart_jours >= 2.0:
                st.caption(f"Dernière activité sur cette conversation il y a {int(ecart_jours)} jour(s).")
        except Exception:
            pass

with st.expander("Presse-papier rapide", expanded=False):
    action_clip = st.selectbox("Action sur le texte copié", ["Résumer", "Traduire en français", "Expliquer simplement"])
    if st.button("Analyser le presse-papier"):
        texte_clip = lire_presse_papier_windows()
        if not texte_clip:
            st.warning("Le presse-papier est vide ou ne contient pas de texte.")
        else:
            consigne = {
                "Résumer": "Résume brièvement et clairement ce texte en français :",
                "Traduire en français": "Traduis ce texte en français naturel :",
                "Expliquer simplement": "Explique ce texte de façon simple et claire en français :",
            }[action_clip]
            prompt_clip = f"{consigne}\n\n{texte_clip[:3500]}"
            try:
                with st.spinner("Analyse du presse-papier..."):
                    rep_clip = (
                        generer_texte_cloud(prompt_clip, cle_api_saisie, MODELE_CLOUD)
                        if (utiliser_cloud and autoriser_cloud)
                        else generer_texte_local(prompt_clip, MODELE_LOCAL)
                    )
                st.session_state.messages.append({"role": "user", "content": f"[Presse-papier – {action_clip}]"})
                st.session_state.messages.append({"role": "assistant", "content": rep_clip})
                st.session_state.conv_id = sauvegarder_conversation(conn_db, st.session_state.conv_id, st.session_state.messages)
                st.rerun()
            except Exception as exc:
                st.error(f"Erreur presse-papier : {exc}")

filtre_nom = st.text_input(
    "Rechercher un fichier ou document par nom",
    placeholder="Ex : cours analyse, facture, TP bash, photo...",
)

noms_filtres = (
    [n for n in noms_disponibles if filtre_nom.strip().lower() in n.lower()]
    if filtre_nom.strip()
    else noms_disponibles
)

onglet_assistant, onglet_docs, onglet_orga, onglet_diag = st.tabs(
    ["Assistant", "Documents & RAG", "Organisation & Photos", "Diagnostic"]
)

with onglet_assistant:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    invite = _hermes_scroll_bas()
    invite = st.chat_input("Écris ta demande à Hermes IA...")
    if invite:
        st.session_state.messages.append({"role": "user", "content": invite})
        try:
            with st.spinner("Hermes IA réfléchit..."):
                msg_low = invite.lower().strip()
                declenche_comptage_theme = any(
                    k in msg_low
                    for k in [
                        "combien de fichier", "combien de document", "combien de pdf",
                        "quels fichiers traitent", "quels documents traitent", "quels pdf traitent",
                        "fichiers qui parlent", "documents qui parlent", "pdf qui parlent",
                        "fichiers sur ", "documents sur ", "pdf sur "
                    ]
                )
                if declenche_comptage_theme:
                    mots_stop_th = {
                        "combien", "fichiers", "fichier", "documents", "document", "pdfs", "pdf",
                        "traite", "traitent", "parle", "parlent", "qui", "que", "quoi", "quel",
                        "quelle", "quels", "quelles", "sur", "dans", "avec", "pour", "des", "les",
                        "une", "est", "sont", "optique", "geometrique", "g?om?trique"
                    }
                    mots_th = [
                        w for w in re.findall(r"[\wÀ-ÿ_-]{3,}", msg_low)
                        if w not in mots_stop_th
                    ]
                    if "optique" in msg_low and "optique" not in mots_th:
                        mots_th.append("optique")
                    if ("g?om?trique" in msg_low or "geometrique" in msg_low) and "g?om?trique" not in mots_th:
                        mots_th.append("g?om?trique")

                    try:
                        rows_th = conn_db.execute("SELECT fichier_nom, contenu FROM chunks_pdf").fetchall()
                        texte_chunks_th = {}
                        for fn_th, ct_th in rows_th:
                            k_th = str(fn_th)
                            texte_chunks_th[k_th] = (texte_chunks_th.get(k_th, "") + " " + (ct_th or "")).lower()
                    except Exception:
                        texte_chunks_th = {}

                    trouves_th = []
                    for nom_f in list(dict.fromkeys(noms_disponibles)):
                        chemin_f = mapping_noms.get(nom_f, "")
                        p_obj = Path(chemin_f) if chemin_f else Path(nom_f)
                        dossier_parent = p_obj.parent.name if str(p_obj.parent) not in ("", ".") else "racine"
                        corps_rech = f"{nom_f} {dossier_parent} {texte_chunks_th.get(nom_f, '')}".lower()

                        match_ok = bool(mots_th) and any(mt in corps_rech for mt in mots_th)
                        if not match_ok and mots_th and p_obj.suffix.lower() == ".pdf" and chemin_f and "construire_contexte_rapide_pdf" in globals():
                            try:
                                ext_th, _ = construire_contexte_rapide_pdf(chemin_f, 1, 5, 3500)
                                if ext_th and any(mt in ext_th.lower() for mt in mots_th):
                                    match_ok = True
                            except Exception:
                                pass

                        if match_ok:
                            trouves_th.append((nom_f, p_obj.suffix.lower() or "sans ext", dossier_parent))

                    if trouves_th:
                        lignes_th = [
                            f"{i}. **{nf}** (`{ex}`, dossier : `{dp}`)"
                            for i, (nf, ex, dp) in enumerate(trouves_th[:50], start=1)
                        ]
                        reponse = f"J'ai trouv? **{len(trouves_th)}** fichier(s) correspondant ? ta recherche :\n\n" + "\n".join(lignes_th)
                    else:
                        reponse = "Je n'ai trouv? aucun fichier correspondant ? ce th?me dans les dossiers surveill?s actuellement."
                    st.session_state.messages.append({"role": "assistant", "content": reponse})
                    st.session_state.conv_id = sauvegarder_conversation(conn_db, st.session_state.conv_id, st.session_state.messages)
                    st.rerun()

                mots_liste = [
                    "liste des documents", "liste moi", "liste tous", "liste tout", "trouve les documents", "donne moi la liste", "donne-moi la liste",
                    "donne moi les documents", "donne-moi les documents", "quels sont les documents",
                    "quels documents", "quels pdf", "liste des pdf", "documents à ta disposition",
                    "documents a ta disposition", "tes documents", "liste tout", "tous les documents",
                    "tous les fichiers", "uniquement les", "seulement les", "que les fichiers",
                    "que les documents", "fichiers pdf", "documents sur"
                ]
                if any(m in msg_low for m in mots_liste):
                    ext_map = {
                        "pdf": {".pdf"},
                        "pdfs": {".pdf"},
                        "word": {".doc", ".docx"},
                        "texte": {".txt", ".md", ".rtf"},
                        "textes": {".txt", ".md", ".rtf"},
                        "excel": {".xls", ".xlsx", ".csv"},
                        "powerpoint": {".ppt", ".pptx"},
                        "image": {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"},
                        "images": {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"},
                        "code": {".py", ".cpp", ".c", ".h", ".sh", ".js", ".ts", ".html", ".css", ".json"},
                    }
                    exts_cibles = set()
                    for cle_ext, set_ext in ext_map.items():
                        if re.search(rf"\b{re.escape(cle_ext)}\b", msg_low):
                            exts_cibles |= set_ext
                    for m_ext in re.findall(r"\.(pdf|docx?|txt|md|csv|xlsx?|pptx?|png|jpe?g|webp|py|c|cpp|sh|json)\b", msg_low):
                        exts_cibles.add("." + m_ext.lower())

                    mots_stop = {
                        "liste", "donne", "moi", "les", "des", "une", "que", "qui", "quoi",
                        "quels", "quelle", "quelles", "documents", "document", "fichiers", "fichier",
                        "uniquement", "seulement", "tout", "tous", "sur", "dans", "avec", "pour",
                        "par", "nature", "type", "veux", "voudrais", "disponibles", "disposition",
                        "pdf", "pdfs", "word", "texte", "textes", "excel", "powerpoint", "image", "images", "code"
                    }
                    mots_stop_filtre = {
                        "trouve", "trouver", "cherche", "chercher", "liste", "lister", "affiche", "afficher",
                        "montre", "montrer", "donne", "donner", "quels", "quelle", "quelles", "quel",
                        "documents", "document", "fichiers", "fichier", "cours", "lien", "avec", "pour",
                        "dans", "sur", "les", "des", "une", "est", "sont", "qui", "que", "quoi",
                        "par", "nature", "type", "veux", "voudrais", "disponibles", "disposition",
                        "pdf", "pdfs", "word", "texte", "textes", "excel", "powerpoint", "image", "images", "code"
                    }
                    mots_filtre = [w for w in re.findall(r"[\wÀ-ÿ_-]{3,}", msg_low) if w not in mots_stop_filtre]

                    try:
                        rows_idx = conn_db.execute("SELECT fichier_nom, COUNT(*) FROM chunks_pdf GROUP BY fichier_nom").fetchall()
                        counts_idx = {str(fn): int(nb) for fn, nb in rows_idx}
                    except Exception:
                        counts_idx = {}

                    docs_bureautiques = {".pdf", ".doc", ".docx", ".txt", ".md", ".rtf", ".xls", ".xlsx", ".csv", ".ppt", ".pptx"}
                    base_liste = list(dict.fromkeys(noms_disponibles))
                    if not exts_cibles and not mots_filtre and not any(x in msg_low for x in ["liste tout", "tous les fichiers"]):
                        filtres_doc = [
                            n for n in base_liste
                            if Path(mapping_noms.get(n, n)).suffix.lower() in docs_bureautiques
                        ]
                        if filtres_doc:
                            base_liste = filtres_doc

                    candidats_ext = []
                    for nom_f in base_liste:
                        chemin_f = mapping_noms.get(nom_f, "")
                        p_obj = Path(chemin_f) if chemin_f else Path(nom_f)
                        ext_f = p_obj.suffix.lower()
                        dossier_parent = p_obj.parent.name if str(p_obj.parent) not in ("", ".") else "racine"
                        if exts_cibles and ext_f not in exts_cibles:
                            continue
                        candidats_ext.append((nom_f, p_obj, ext_f, dossier_parent))

                    resultats_filtres = [
                        item for item in candidats_ext
                        if not mots_filtre or any(mf in f"{item[0]} {item[3]}".lower() for mf in mots_filtre)
                    ]

                    if mots_filtre:
                        try:
                            rows_txt = conn_db.execute("SELECT fichier_nom, contenu FROM chunks_pdf").fetchall()
                            contenu_par_fichier = {}
                            for fn_t, ct_t in rows_txt:
                                k_fn = str(fn_t)
                                contenu_par_fichier[k_fn] = (contenu_par_fichier.get(k_fn, "") + " " + (ct_t or "")).lower()
                        except Exception:
                            contenu_par_fichier = {}

                        resultats_contenu = []
                        for nom_f, p_obj, ext_f, dossier_parent in candidats_ext:
                            cible_texte = f"{nom_f} {dossier_parent} {contenu_par_fichier.get(nom_f, '')}".lower()
                            if any(mf in cible_texte for mf in mots_filtre):
                                resultats_contenu.append((nom_f, p_obj, ext_f, dossier_parent))

                        if not resultats_contenu and "construire_contexte_rapide_pdf" in globals():
                            for nom_f, p_obj, ext_f, dossier_parent in list(resultats_filtres)[:35]:
                                chemin_f = mapping_noms.get(nom_f, "")
                                if ext_f == ".pdf" and chemin_f:
                                    try:
                                        ext_rap, _ = construire_contexte_rapide_pdf(chemin_f, 1, 4, 3000)
                                        if ext_rap and any(mf in ext_rap.lower() for mf in mots_filtre):
                                            resultats_contenu.append((nom_f, p_obj, ext_f, dossier_parent))
                                    except Exception:
                                        pass

                        if resultats_contenu:
                            resultats_filtres = resultats_contenu

                    if resultats_filtres:
                        lignes_docs = []
                        for idx_num, (nom_f, p_obj, ext_f, dossier_parent) in enumerate(resultats_filtres[:100], start=1):
                            try:
                                taille_ko = p_obj.stat().st_size / 1024
                                taille_str = f"{taille_ko:.1f} Ko" if taille_ko < 1024 else f"{taille_ko / 1024:.2f} Mo"
                            except Exception:
                                taille_str = "taille inconnue"
                            nb_ch = counts_idx.get(nom_f, 0)
                            etat_idx = f"indexé ({nb_ch} chunks)" if nb_ch > 0 else "non indexé"
                            ext_aff = ext_f if ext_f else "sans ext"
                            lignes_docs.append(f"{idx_num}. **{nom_f}** (`{ext_aff}`, {taille_str}, dossier : `{dossier_parent}`, {etat_idx})")
                        tronque_note = f"\n\n*(Affichage limité aux 100 premiers sur {len(resultats_filtres)} correspondances.)*" if len(resultats_filtres) > 100 else ""
                        reponse = f"Documents correspondants ({len(resultats_filtres)}) :\n\n" + "\n".join(lignes_docs) + tronque_note
                        st.session_state["derniere_liste_docs"] = [(n_, str(p_)) for n_, p_, _e, _d in resultats_filtres[:100]]
                    else:
                        reponse = "Aucun document ne correspond à cette nature ou à ce filtre."
                        st.session_state["derniere_liste_docs"] = []
                    st.session_state.messages.append({"role": "assistant", "content": reponse})
                    st.session_state.conv_id = sauvegarder_conversation(conn_db, st.session_state.conv_id, st.session_state.messages)
                    st.rerun()
                resumes_dispo = st.session_state.get("resumes_session", {})
                limite_ctx = 12000 if (utiliser_cloud and autoriser_cloud) else 3200
                contexte_direct = ""
                pages_ref: list[int] = []
                source_brut_ref = ""

                doc_cible_liste = None
                m_idx_liste = re.search(
                    r"(?:document|fichier|pdf|element|élément|numero|numéro|ligne)?\s*\b([1-9][0-9]*)\s*(?:e|ème|eme|er)?\b",
                    msg_low
                )
                if m_idx_liste and st.session_state.get("derniere_liste_docs"):
                    idx_1based = int(m_idx_liste.group(1))
                    liste_mem = st.session_state["derniere_liste_docs"]
                    if 1 <= idx_1based <= len(liste_mem):
                        doc_cible_liste = liste_mem[idx_1based - 1]

                if doc_cible_liste:
                    nom_sel, ch_sel = doc_cible_liste
                    p_sel = Path(ch_sel)
                    if p_sel.exists():
                        if p_sel.suffix.lower() == ".pdf":
                            pages_sel = extraire_texte_pdf_pages(str(p_sel), 1, 20, max_chars=limite_ctx)
                            pages_ref = [pg for pg, _ in pages_sel]
                            source_brut_ref = "\n\n".join(f"[Page {pg}] {tx}" for pg, tx in pages_sel)[:limite_ctx]
                        else:
                            try:
                                source_brut_ref = p_sel.read_text(encoding="utf-8", errors="ignore")[:limite_ctx]
                            except Exception:
                                source_brut_ref = ""
                        ext_propre = source_brut_ref if source_brut_ref else "[Contenu texte non extractible directement, fichier binaire ou volumineux]"
                        contexte_direct = (
                            f"Document s?lectionn? : {nom_sel}\n"
                            f"Chemin : {p_sel}\n"
                            f"Consigne : cite toujours le nom exact '{nom_sel}' dans ta r?ponse.\n"
                            f"Extrait : {ext_propre}"
                        )

                if doc_cible_liste:
                    pass
                elif resumes_dispo:
                    dernier_doc, info_doc = next(reversed(resumes_dispo.items()))
                    source_brut_ref = info_doc.get("extrait", "")[:limite_ctx]
                    pages_ref = info_doc.get("pages", [])
                    contexte_direct = (
                        f"Document : {dernier_doc}\n"
                        f"Résumé : {info_doc.get('resume', '')[:1200]}\n"
                        f"Extrait : {source_brut_ref}"
                    )
                elif any(
                    k in invite.lower()
                    for k in ["quels sont les documents", "donne moi les documents", "donne-moi les documents", "liste des documents", "quels pdf", "liste des pdf", "documents à ta disposition", "documents a ta disposition"]
                ):
                    if pdfs_disponibles:
                        liste_txt = "\n".join(f"- {nom_pdf}" for nom_pdf in pdfs_disponibles[:40])
                        reponse = f"Voici les documents PDF détectés ({len(pdfs_disponibles)}) :\n\n{liste_txt}\n\nPrécise le nom du document ou ta question pour que je cherche dedans."
                    elif noms_disponibles:
                        liste_txt = "\n".join(f"- {nom_f}" for nom_f in noms_disponibles[:40])
                        reponse = f"Aucun PDF trouvé, mais voici les fichiers détectés ({len(noms_disponibles)}) :\n\n{liste_txt}"
                    else:
                        reponse = "Aucun document détecté dans les dossiers surveillés pour le moment."
                elif (not doc_cible_liste) and pdfs_disponibles and any(
                    mot in invite.lower()
                    for mot in ["cours", "pdf", "chapitre", "définition", "c'est quoi", "question", "page", "document", "résume"]
                ):
                    mots_q = [m.lower() for m in re.findall(r"[\wÀ-ÿ_-]{3,}", invite) if m.lower() not in {"document", "pdf", "cours", "chapitre", "question", "résume", "resume", "page", "parle", "parler", "quel", "quelle", "quoi", "avec", "dans", "pour", "sur", "les", "des", "une", "est"}]
                    meilleur_pdf = None
                    meilleur_score = -1
                    for cand in pdfs_disponibles:
                        nom_low = cand.lower()
                        score = sum(1 for mot in mots_q if mot in nom_low)
                        if score > meilleur_score:
                            meilleur_score = score
                            meilleur_pdf = cand
                    premier_pdf = meilleur_pdf if (meilleur_pdf and meilleur_score > 0) else (pdf_cible if ("pdf_cible" in locals() and pdf_cible in mapping_noms) else pdfs_disponibles[0])
                    if not (meilleur_pdf and meilleur_score > 0):
                        try:
                            mots_rech = [m.lower() for m in re.findall(r"[\wÀ-ÿ_-]{3,}", invite) if m.lower() not in {"document", "pdf", "cours", "chapitre", "question", "résume", "resume", "page", "parle", "parler", "quel", "quelle", "quoi", "avec", "dans", "pour", "sur", "les", "des", "une", "est"}]
                            if mots_rech:
                                lignes_ch = conn_db.execute("SELECT fichier_nom, page, contenu FROM chunks_pdf").fetchall()
                                classes = []
                                for fn_c, pg_c, ct_c in lignes_ch:
                                    tx_c = (ct_c or "")
                                    sc_c = sum(tx_c.lower().count(mk) for mk in mots_rech)
                                    if sc_c > 0:
                                        classes.append((sc_c, fn_c, pg_c, tx_c))
                                classes.sort(key=lambda item: item[0], reverse=True)
                                if classes:
                                    top_fn = classes[0][1]
                                    if top_fn in mapping_noms:
                                        premier_pdf = top_fn
                        except Exception:
                            pass
                    if premier_pdf in mapping_noms:
                        ext_rapide, nums_rapides = construire_contexte_rapide_pdf(mapping_noms[premier_pdf], 1, 8, limite_ctx)
                        if ext_rapide:
                            source_brut_ref = ext_rapide[:limite_ctx]
                            pages_ref = nums_rapides
                            contexte_direct = f"Document : {premier_pdf}\nExtrait : {source_brut_ref}"

                if utiliser_cloud:
                    if not autoriser_cloud:
                        reponse = "Envoi vers le Cloud non autorisé. Coche la case correspondante dans le volet latéral."
                    else:
                        prompt_final = (
                            f"Cite les numéros de page [Page X] quand tu utilises l'extrait.\n{contexte_direct}\n\nQuestion : {invite}"
                            if contexte_direct
                            else invite
                        )
                        hist_ = construire_historique(st.session_state.messages)
                        if hist_:
                            prompt_final = "Historique de la conversation :\n" + hist_ + "\n\n" + prompt_final
                        reponse = generer_texte_cloud(prompt_final, cle_api_saisie, MODELE_CLOUD, image_pil=image_pil_active if 'image_pil_active' in globals() or 'image_pil_active' in locals() else None)
                        if contexte_direct:
                            reponse = verifier_et_formater_reponse_pdf(reponse, source_brut_ref, pages_ref)
                else:
                    prompt_final = (
                        f"Réponds brièvement et clairement en français en citant [Page X] si applicable.\n{contexte_direct}\n\nQuestion : {invite}"
                        if contexte_direct
                        else f"Réponds brièvement et clairement en français.\nQuestion : {invite}"
                    )
                    hist_ = construire_historique(st.session_state.messages)
                    if hist_:
                        prompt_final = "Historique de la conversation :\n" + hist_ + "\n\n" + prompt_final
                    reponse = generer_texte_local(prompt_final, MODELE_LOCAL)
                    if contexte_direct:
                        reponse = verifier_et_formater_reponse_pdf(reponse, source_brut_ref, pages_ref)
        except Exception as exc:
            reponse = f"Erreur lors de la réponse : {exc}"

        st.session_state.messages.append({"role": "assistant", "content": reponse})
        st.session_state.conv_id = sauvegarder_conversation(conn_db, st.session_state.conv_id, st.session_state.messages)
        st.rerun()

with onglet_docs:
    sel_nom = st.selectbox("Fichiers trouvés (par nom)", noms_filtres if noms_filtres else ["Aucun résultat"])
    col_btn, _ = st.columns([1, 4])
    with col_btn:
        if st.button("Ouvrir", type="primary", use_container_width=True):
            if sel_nom in mapping_noms:
                try:
                    ouvrir_fichier_systeme(mapping_noms[sel_nom])
                    st.success(f"Ouverture de {sel_nom}")
                except Exception as exc:
                    st.error(str(exc))

    st.divider()
    pdf_cible = st.selectbox("Document PDF", pdfs_disponibles if pdfs_disponibles else ["Aucun PDF détecté"])

    with st.expander("Paramètres de lecture et d'indexation", expanded=False):
        c_p1, c_p2, c_p3 = st.columns(3)
        p_debut = c_p1.number_input("Page début", min_value=1, value=1)
        p_fin = c_p2.number_input("Page fin", min_value=1, value=17)
        max_car = c_p3.number_input("Limite caractères", min_value=2000, value=24000, step=2000)

    c_act1, c_act2 = st.columns(2)
    with c_act1:
        if st.button("Résumer ce document", use_container_width=True):
            if pdf_cible in mapping_noms:
                try:
                    pages = extraire_texte_pdf_pages(mapping_noms[pdf_cible], int(p_debut), int(p_fin), int(max_car))
                    texte_brut = "\n\n".join(f"[Page {pg}] {tx}" for pg, tx in pages)
                    nums_pages = [pg for pg, _ in pages]
                    prompt_res = f"Résume de façon claire et structurée ce document ({pdf_cible}) en mentionnant les pages [Page X] :\n\n{texte_brut}"
                    with st.spinner("Résumé en cours..."):
                        res = (
                            generer_texte_cloud(prompt_res, cle_api_saisie, MODELE_CLOUD)
                            if (utiliser_cloud and autoriser_cloud)
                            else generer_texte_local(prompt_res, MODELE_LOCAL)
                        )
                    res_verifie = verifier_et_formater_reponse_pdf(res, texte_brut, nums_pages)
                    st.session_state.resumes_session[pdf_cible] = {
                        "resume": res_verifie,
                        "extrait": texte_brut[:12000],
                        "pages": nums_pages,
                    }
                    st.markdown(res_verifie)
                except Exception as exc:
                    st.error(f"Erreur résumé : {exc}")

    with c_act2:
        if st.button("Indexer ce PDF (optionnel)", type="secondary", use_container_width=True):
            if pdf_cible in mapping_noms:
                try:
                    with st.spinner("Indexation locale via Ollama..."):
                        nb = indexer_pdf_sqlite(conn_db, mapping_noms[pdf_cible], int(p_debut), min(int(p_fin), int(p_debut) + 14))
                    st.success(f"{nb} extrait(s) indexé(s) pour {pdf_cible}.")
                except Exception as exc:
                    st.error(f"Erreur indexation : {exc}")

    question_doc = st.text_input("Question sur ce document", placeholder="Ex : c'est quoi l'injection ?")
    if st.button("Poser la question", type="primary"):
        if question_doc.strip():
            try:
                info_cible = st.session_state.get("resumes_session", {}).get(pdf_cible)
                limite_q = 10000 if (utiliser_cloud and autoriser_cloud) else 3200
                if info_cible:
                    ext_cible = info_cible.get("extrait", "")[:limite_q]
                    res_cible = info_cible.get("resume", "")[:1000]
                    pages_cible = info_cible.get("pages", [])
                    prompt_q = (
                        f"Document : {pdf_cible}\n"
                        f"Résumé : {res_cible}\n"
                        f"Extrait : {ext_cible}\n\n"
                        f"Question : {question_doc.strip()}\n"
                        "Cite les numéros de page [Page X]."
                    )
                elif pdf_cible in mapping_noms:
                    ext_cible, pages_cible = construire_contexte_rapide_pdf(mapping_noms[pdf_cible], int(p_debut), int(p_fin), limite_q)
                    ext_cible = ext_cible[:limite_q]
                    prompt_q = f"Document : {pdf_cible}\nExtrait : {ext_cible}\n\nQuestion : {question_doc.strip()}\nCite les numéros de page [Page X]."
                else:
                    ext_cible, pages_cible = "", []
                    prompt_q = question_doc.strip()

                with st.spinner("Réponse rapide..."):
                    rep_q = (
                        generer_texte_cloud(prompt_q, cle_api_saisie, MODELE_CLOUD)
                        if (utiliser_cloud and autoriser_cloud)
                        else generer_texte_local(f"Réponds brièvement en français.\n{prompt_q}", MODELE_LOCAL)
                    )
                rep_finale = verifier_et_formater_reponse_pdf(rep_q, ext_cible, pages_cible)
                st.markdown(rep_finale)
            except Exception as exc:
                st.error(f"Erreur lors de la réponse : {exc}")

with onglet_orga:
    st.subheader("Déplacer ou renommer un fichier")
    cible_orga = st.selectbox("Fichier cible", noms_filtres if noms_filtres else ["Aucun fichier"], key="cible_orga")
    nouveau_nom = st.text_input("Nouveau nom (optionnel)", placeholder="Laisser vide pour garder le nom actuel")
    destinations = {d.name: d for d in dossiers_surveilles()}
    dest_nom = st.selectbox("Dossier de destination", list(destinations.keys()) if destinations else ["Documents"])

    if st.button("Appliquer le déplacement / renommage", type="primary"):
        if not autoriser_actions:
            st.warning("Active d'abord l'autorisation des actions sur les fichiers.")
        elif cible_orga in mapping_noms and dest_nom in destinations:
            src = Path(mapping_noms[cible_orga])
            final_name = nouveau_nom.strip() if nouveau_nom.strip() else src.name
            if not Path(final_name).suffix and src.suffix:
                final_name = Path(final_name).name
                if final_name and src.suffix and not final_name.lower().endswith(src.suffix.lower()):
                    final_name += src.suffix
            base_dest = Path(destinations[dest_nom]).resolve()
            dst = (base_dest / final_name).resolve()
            if not final_name or not dst.is_relative_to(base_dest) or dst == base_dest:
                st.error("Nom ou chemin de destination invalide.")
                st.stop()
            if dst.exists():
                st.warning("Un fichier du même nom existe déjà.")
                st.stop()
            try:
                os.replace(str(src), str(dst))
                conn_db.execute(
                    "INSERT INTO journal_actions (action, source_path, dest_path, meta_json) VALUES (?, ?, ?, ?)",
                    ("deplacer", str(src), str(dst), json.dumps({"nom": final_name})),
                )
                conn_db.commit()
                st.session_state.scan_token += 1
                charger_index_fichiers.clear()
                st.success(f"Fichier enregistré sous : {final_name}")
            except Exception as exc:
                st.error(f"Erreur : {exc}")

    st.divider()
    st.subheader("Photos détectées (par nom)")
    filtre_photo = st.text_input("Filtrer les photos", placeholder="Ex : capture, photo, schema...")
    liste_ph = (
        [p for p in photos_disponibles if filtre_photo.strip().lower() in p.lower()]
        if filtre_photo.strip()
        else photos_disponibles
    )
    masquer_icones = st.checkbox("Masquer icônes et ressources système", value=True, key="masquer_icones_photos")
    mots_bruit = ("idle_", "icon0", "default_avatar", "fifasetup", "background", "sidebar", "ic_launcher", "icone_hermes", "hashlib-blake2-tree")
    base_ph = [ph for ph in photos_disponibles if not (masquer_icones and any(b in ph.lower() for b in mots_bruit))]
    liste_ph_aff = [ph for ph in base_ph if filtre_photo.strip().lower() in ph.lower()] if filtre_photo.strip() else base_ph
    if liste_ph_aff:
        st.markdown("\n".join(f"{i}. `{ph}`" for i, ph in enumerate(liste_ph_aff[:25], start=1)))
    else:
        st.write("Aucune photo correspondante.")

with onglet_diag:
    st.subheader("État du système")
    nb_chunks_total = conn_db.execute("SELECT COUNT(*) FROM chunks_pdf").fetchone()[0]
    nb_convs = conn_db.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
    st.write(f"Version : v{APP_VERSION}")
    st.write(f"Modèle local : {MODELE_LOCAL}")
    st.write(f"Modèle embeddings : {MODELE_EMBED}")
    st.write(f"Modèle cloud : {MODELE_CLOUD}")
    st.write(f"Fichiers détectés : {len(fichiers_trouves)}")
    st.write(f"Documents PDF : {len(pdfs_disponibles)}")
    st.write(f"Photos : {len(photos_disponibles)}")
    st.write(f"Conversations enregistrées : {nb_convs}")
    st.write(f"Extraits indexés dans SQLite : {nb_chunks_total}")
