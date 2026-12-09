from datetime import datetime, timedelta, timezone

def obtenir_date_actuelle_wat() -> str:
    tz_wat = timezone(timedelta(hours=1))
    return datetime.now(tz_wat).strftime("%A %d %B %Y, %H:%M")
import os
import streamlit as st

def _format_reponse_cloud(val):
    if val is None:
        return "Bonjour ! Comment puis-je t'aider ?"
    if isinstance(val, str):
        txt = val.strip()
        return txt if txt else "Bonjour ! Comment puis-je t'aider ?"
    if isinstance(val, list):
        morceaux = []
        for item in val:
            if isinstance(item, str):
                if item.strip():
                    morceaux.append(item.strip())
            elif isinstance(item, dict):
                t = item.get("text") or item.get("content") or str(item)
                if str(t).strip():
                    morceaux.append(str(t).strip())
            else:
                if str(item).strip():
                    morceaux.append(str(item).strip())
        res = "\n\n".join(morceaux).strip()
        return res if res else "Bonjour ! Comment puis-je t'aider ?"
    if isinstance(val, dict):
        t = val.get("text") or val.get("content") or str(val)
        res = str(t).strip()
        return res if res else "Bonjour ! Comment puis-je t'aider ?"
    res = str(val).strip()
    return res if res else "Bonjour ! Comment puis-je t'aider ?"


def _to_clean_str(val):
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        parts = []
        for x in val:
            if isinstance(x, str):
                parts.append(x)
            elif isinstance(x, dict):
                parts.append(str(x.get("text") or x.get("content") or x))
            else:
                parts.append(str(x))
        return "\n".join(item for item in parts if item).strip()
    if isinstance(val, dict):
        return str(val.get("text") or val.get("content") or val).strip()
    return str(val).strip()


def _normaliser_texte_reponse(val):
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        morceaux = []
        for item in val:
            if isinstance(item, str):
                morceaux.append(item)
            elif isinstance(item, dict):
                morceaux.append(str(item.get("text") or item.get("content") or item))
            else:
                morceaux.append(str(item))
        return "\n".join(m for m in morceaux if m).strip()
    if isinstance(val, dict):
        return str(val.get("text") or val.get("content") or val).strip()
    return str(val).strip()


CODE_ACCES_AMIS = ""
if CODE_ACCES_AMIS and not st.session_state.get("_ok_code"):
    st.title("Hermes IA - Acces invite")
    c = st.text_input("Code d acces :", type="password")
    if st.button("Entrer"):
        if c.strip() == CODE_ACCES_AMIS:
            st.session_state["_ok_code"] = True
            st.rerun()
        else:
            st.error("Code incorrect")
    st.stop()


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
    rechercher_web_cloud,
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
    instruction_locale = f"Date et heure actuelles (WAT) : {obtenir_date_actuelle_wat()}.\n\n" +  PERSONA_HERMES + "\n\n"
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
                    lignes_res.append(f"- {chemin}")
            return "\n".join(lignes_res)
        except Exception as exc:
            return f"Erreur lors de la recherche : {exc}"

    if outil == "rechercher_web":
        if not arg:
            return "Precise une requete a rechercher sur le web."
        return f"Resultats web pour '{arg}' :\n{rechercher_web_cloud(arg, max_resultats=5)}"

    return f"Action non autorisee ou inconnue : {outil}"


def analyser_et_executer_action_cloud(conn_db: sqlite3.Connection, texte_reponse: str) -> tuple[bool, str]:
    # Attend une ligne commen?ant par ACTION: nom_outil | argument
    for ligne in (texte_reponse or "").splitlines():
        s = ligne.strip()
        if s.upper().startswith("ACTION:"):
            contenu_action = s.split(":", 1)[1].strip()
            if "|" in contenu_action:
                nom_outil, argument = contenu_action.split("|", 1)
                nom_outil, argument = contenu_action, ""
            resultat = executer_outil_cloud(conn_db, nom_outil, argument)
            return True, resultat
    return False, texte_reponse


import re as _re_sec

def _nettoyer_erreur_api(msg: str) -> str:
    return _re_sec.sub(r"([?&]key=)[^&\s]+", r"\1[MASQUEE]", str(msg))

def generer_texte_cloud(prompt: str, api_key: str, modele: str = MODELE_CLOUD, image_pil=None) -> str:
    _r = "Tu es Hermes, un assistant conçu et créé par OKOSSI Elie Gedeon. Si on te demande qui t'a créé, conçu ou développé, réponds toujours que tu as été créé par OKOSSI Elie Gedeon. Ne dis jamais que tu as été créé par Google.\n\n"
    if isinstance(prompt, str) and "OKOSSI Elie Gedeon" not in prompt:
        prompt = _r + prompt
    cle = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not cle:
        raise RuntimeError("Renseigne ta clé API Gemini dans le volet latéral pour utiliser le mode Cloud.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{modele}:generateContent?key={cle}"
    prefixe_cloud = f"Date et heure actuelles (WAT) : {obtenir_date_actuelle_wat()}.\n\n" +  PERSONA_HERMES + " (mode Cloud via Gemini.)\n\n"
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
        taux_ancrage = 0.0

    if not pages_citees:
        pages_info = f"Pages consultées : {', '.join(str(p) for p in pages_valides[:5])}" if pages_valides else "Référence documentaire générale"
        reponse_formatee = f"{reponse}\n\n> {pages_info}"
        reponse_formatee = reponse

    if pages_ok and taux_ancrage >= 0.35 and pages_citees:
        badge = "Confiance : Haute (ancrage vérifié et pages citées)"
    elif taux_ancrage >= 0.15 or pages_ok:
        badge = "Confiance : Moyenne (vérification partielle dans l'extrait)"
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
    import os
    if os.environ.get("STREAMLIT_SERVER_HEADLESS") == "true" and not os.environ.get("OLLAMA_LOCAL_FORCE"):
        raise RuntimeError("Ouverture directe d'un fichier local indisponible sur le serveur web.")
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
            st.session_state.messages = [{"role": "assistant", "content": MESSAGE_ACCUEIL}]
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
            st.error(str(exc))



st.title("Hermes IA")
st.caption("Recherche web en temps réel et assistant Cloud")


prompt = st.chat_input("Écris ton message ou ta question...")
if prompt:
    st.session_state.setdefault("messages", [])
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    cle_active = (cle_api_saisie or _cle_api_serveur()).strip() if utiliser_cloud else ""
    if utiliser_cloud and not cle_active:
        reponse = "Ajoute une clé API Gemini (dans la barre latérale ou dans les Secrets Streamlit) pour discuter en mode Cloud."
        try:
            historique_avant = st.session_state["messages"][:-1]
            try:
                texte_brut = generer_texte_cloud(
                    prompt,
                    historique=historique_avant,
                    cle_api=cle_active,
                )
            except TypeError:
                texte_brut = generer_texte_cloud(prompt, cle_active)

            if not isinstance(texte_brut, str):
                texte_brut = str(texte_brut)

            reponse = texte_brut
            reset_conv = False
            res_action = analyser_et_executer_action_cloud(conn_db, texte_brut)
            if isinstance(res_action, tuple):
                if len(res_action) == 3:
                    _, res_texte, reset_conv = res_action
                    if isinstance(res_texte, str) and res_texte.strip():
                        reponse = res_texte
                elif len(res_action) == 2:
                    val0, reset_conv = res_action
                    if isinstance(val0, str) and val0.strip():
                        reponse = val0

            if reset_conv:
                st.session_state["messages"] = []
        except Exception as exc:
            reponse = f"Erreur lors du traitement : {exc}"

    if "reponse" not in locals() or not reponse:
        reponse = locals().get("reponse_ia") or locals().get("texte_reponse") or locals().get("reply")
    if not reponse and "generer_texte_cloud" in globals():
        _q = locals().get("prompt") or locals().get("question") or locals().get("message_utilisateur") or ""
        if _q:
            try:
                reponse = generer_texte_cloud(_q)
            except TypeError:
                try:
                    reponse = generer_texte_cloud(_q, st.session_state.get("messages", []))
                except Exception as _err:
                    reponse = _format_reponse_cloud(locals().get("reponse"))
            except Exception as _err:
                reponse = _format_reponse_cloud(locals().get("reponse"))
        else:
            reponse = "Je suis prêt. Comment puis-je t'aider ?"
        try:
            reponse = generer_texte_cloud(_q)
        except TypeError:
            try:
                reponse = generer_texte_cloud(_q, st.session_state.get("messages", []))
            except Exception as _err:
                reponse = _format_reponse_cloud(locals().get("reponse"))
        except Exception as _err:
            reponse = _format_reponse_cloud(locals().get("reponse"))
    else:
        reponse = "Je suis prêt. Comment puis-je t'aider ?"
    if not reponse:
        reponse = "Je suis prêt. Comment puis-je t'aider ?"
    if "reponse" in locals():
        reponse = _normaliser_texte_reponse(reponse) or "Je suis prêt. Comment puis-je t'aider ?"
    if "reponse" in locals():
        reponse = _to_clean_str(reponse) or "Réponse vide reçue du modèle Cloud."
    reponse = _format_reponse_cloud(reponse) if "reponse" in locals() else "Bonjour ! Comment puis-je t'aider ?"
    st.session_state["messages"].append({"role": "assistant", "content": reponse})
    with st.chat_message("assistant"):
        st.markdown(reponse)

# [HERMES_PC_UI_SYNC]
def _rendre_interface_pc_web():
    import os, streamlit as st
    _is_cloud = bool(os.environ.get("STREAMLIT_SERVER_HEADLESS"))
    st.sidebar.markdown("## Hermes IA v1.0")
    st.sidebar.caption("Assistant Cloud & PC")
    if st.sidebar.button("Nouvelle conversation", use_container_width=True, key="_pc_btn_nouvelle_conv"):
        st.session_state.clear()
        st.rerun()
    _mode = st.sidebar.radio("Mode de fonctionnement", ["Cloud (Consentement requis)", "Local (Hors ligne - Ollama)"], index=0 if _is_cloud else 1, key="_pc_ui_1")
    st.sidebar.checkbox("Autoriser les actions sur les fichiers", value=not _is_cloud, key="_pc_ui_2")
    with st.sidebar.expander("Accès actif et dossiers"):
        st.caption("Mode Cloud actif" if _is_cloud else "Dossiers locaux actifs")
    if st.sidebar.button("Actualiser l'index", use_container_width=True, key="_pc_auto_1"):
        st.info("Indexation locale disponible sur PC." if _is_cloud else "Index actualisé.")
    if st.sidebar.button("Libérer mémoire Ollama", use_container_width=True, key="_pc_auto_2"):
        st.info("Ollama tourne uniquement sur le PC local." if _is_cloud else "Mémoire Ollama libérée.")
    if st.sidebar.button("Annuler la dernière action", use_container_width=True, key="_pc_auto_3"):
        st.info("Aucune action locale récente à annuler.")
    with st.expander("Presse-papier rapide"):
        st.text_area("Texte rapide", key="_presse_papier_pc", height=80)
    st.text_input("Rechercher un fichier ou un document par nom", placeholder="Ex : cours analyse, facture, TP bash, photo...", key="_pc_ui_3")
    t1, t2, t3, t4 = st.tabs(["Assistant", "Documents et RAG", "Organisation et photos", "Diagnostic"])
    with t2:
        autorise_docs = st.checkbox(
            "J'autorise Hermès à lire uniquement les documents que je sélectionne dans cette session",
            value=False,
            key="_pc_auth_docs_session",
        )
        if not autorise_docs:
            st.warning("Accès aux documents bloqué : coche l'autorisation ci-dessus pour importer ou analyser un fichier.")
        else:
            fichiers_autorises = st.file_uploader(
                "Sélectionner un ou plusieurs documents (PC ou téléphone)",
                accept_multiple_files=True,
                key="_pc_upload_docs_autorises",
            )
            if fichiers_autorises:
                st.session_state["_hermes_docs_autorises"] = [f.name for f in fichiers_autorises]
                extraits = []
                for f in fichiers_autorises:
                    nom = f.name
                    raw = f.getvalue()
                    texte = ""
                    if nom.lower().endswith(".pdf"):
                        try:
                            import io
                            try:
                                from pypdf import PdfReader
                            except ImportError:
                                from PyPDF2 import PdfReader
                            reader = PdfReader(io.BytesIO(raw))
                            pages_txt = [page.extract_text() or "" for page in reader.pages[:15]]
                            texte = "\n".join(pages_txt).strip()
                        except Exception as e:
                            texte = f"[Lecture PDF indisponible : {e}]"
                    else:
                        texte = raw.decode("utf-8", errors="replace").strip()
                    if texte:
                        extraits.append(f"--- Document autorisé : {nom} ---\n{texte[:4000]}")
                    else:
                        extraits.append(f"--- Document autorisé : {nom} ---\n[Aucun texte extractible]")
                st.session_state["_hermes_contexte_docs"] = "\n\n".join(extraits)
                st.success(f"{len(fichiers_autorises)} document(s) autorisé(s) et lus pour cette session : " + ", ".join(f.name for f in fichiers_autorises))
                with st.expander("Aperçu du texte lu par Hermès"):
                    st.text_area("Contenu extrait", value=st.session_state["_hermes_contexte_docs"], height=180, key="_pc_apercu_docs_lus")
    with t3:
        autorise_photos = st.checkbox(
            "J'autorise Hermès à consulter uniquement les photos que je sélectionne dans cette session",
            value=False,
            key="_pc_auth_photos_session",
        )
        if not autorise_photos:
            st.warning("Accès aux photos bloqué : coche l'autorisation ci-dessus pour importer des images.")
        else:
            photos_autorisees = st.file_uploader(
                "Sélectionner une ou plusieurs photos (PC ou téléphone)",
                type=["png", "jpg", "jpeg", "webp"],
                accept_multiple_files=True,
                key="_pc_upload_photos_autorisees",
            )
            if photos_autorisees:
                st.session_state["_hermes_photos_autorisees"] = [img.name for img in photos_autorisees]
                st.success(f"{len(photos_autorisees)} photo(s) autorisée(s) dans cette session : " + ", ".join(img.name for img in photos_autorisees))
                st.image(photos_autorisees, caption=[img.name for img in photos_autorisees], width=220)
    with t4:
        st.json({"environnement": "Cloud" if _is_cloud else "Local", "createur": "OKOSSI Elie Gedeon"})







_rendre_interface_pc_web()

for msg in st.session_state.get("messages", []):
    with st.chat_message(msg.get("role", "user")):
        st.markdown(msg.get("content", ""))







if "_rendre_interface_pc_web" in globals() and not globals().get("_HERMES_PC_UI_CALLED"):
    globals()["_HERMES_PC_UI_CALLED"] = True


def _texte_depuis_resultat(res):
    if res is None:
        return ""
    if isinstance(res, str):
        return res
    if isinstance(res, list):
        parts = []
        for el in res:
            if isinstance(el, str):
                parts.append(el)
            elif isinstance(el, dict):
                parts.append(str(el.get("text") or el.get("content") or el))
            else:
                parts.append(str(el))
        return "\n".join(x for x in parts if x).strip()
    if isinstance(res, dict):
        return str(res.get("text") or res.get("content") or res).strip()
    return str(res).strip()

if "generer_texte_cloud" in globals() and not getattr(generer_texte_cloud, "_hermes_wrapped", False):
    _orig_gen_cloud = generer_texte_cloud
    def generer_texte_cloud(*args, **kwargs):
        try:
            out = _orig_gen_cloud(*args, **kwargs)
        except Exception as exc:
            return f"Erreur Cloud : {exc}"
        return _texte_depuis_resultat(out) or "Réponse vide reçue du modèle Cloud."
    generer_texte_cloud._hermes_wrapped = True
