from datetime import datetime
import json
import os
from pathlib import Path
import re
import sqlite3
from urllib.parse import quote_plus
import urllib.request


def init_memoire_table(conn_db: sqlite3.Connection) -> None:
    conn_db.execute(
        """
        CREATE TABLE IF NOT EXISTS memoire_apprise (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            mode_origine TEXT NOT NULL,
            contenu TEXT NOT NULL UNIQUE,
            cree_le TEXT NOT NULL
        );
        """
    )
    conn_db.commit()


def enregistrer_memoire_regle(
    conn_db: sqlite3.Connection, contenu: str, mode_origine: str = "Local"
) -> bool:
    regle = " ".join((contenu or "").strip().split())
    if len(regle) < 4:
        return False
    regle = regle[:240]
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        conn_db.execute(
            "INSERT OR IGNORE INTO memoire_apprise (mode_origine, contenu, cree_le) VALUES (?, ?, ?)",
            (mode_origine, regle, now_str),
        )
        conn_db.commit()
        return True
    except sqlite3.Error:
        return False


def recuperer_memoire_active(
    conn_db: sqlite3.Connection, limite: int = 5, max_chars: int = 500
) -> str:
    try:
        rows = conn_db.execute(
            "SELECT contenu FROM memoire_apprise ORDER BY id DESC LIMIT ?",
            (int(limite),),
        ).fetchall()
    except sqlite3.Error:
        return ""
    if not rows:
        return ""
    lignes = [f"- {r[0]}" for r in reversed(rows) if r and r[0]]
    bloc = "Regles et preferences memorisees :\n" + "\n".join(lignes)
    return bloc[:max_chars]


def detecter_et_memoriser_discret(
    conn_db: sqlite3.Connection, prompt_user: str
) -> str | None:
    texte = (prompt_user or "").strip()
    motifs = [
        r"(?i)^(?:retiens|memorise|souviens-toi|note)\s+(?:que\s+)?(.+)$",
        r"(?i)^(?:a partir de maintenant|dorénavant|dorenavant)\s*[:,]?\s*(.+)$",
    ]
    for motif in motifs:
        m = re.match(motif, texte)
        if m:
            regle = m.group(1).strip(" .")
            if enregistrer_memoire_regle(conn_db, regle, mode_origine="Local"):
                return regle
    return None


def dossiers_autorises_cloud(dossiers_session: list[str] | None = None) -> list[Path]:
    dossiers: list[Path] = []
    if dossiers_session:
        for d in dossiers_session:
            pth = Path(d)
            if pth.exists() and pth.is_dir():
                dossiers.append(pth.resolve())
    if not dossiers:
        for defaut in [
            Path.home() / "Documents",
            Path.home() / "Downloads",
            Path.home() / "Desktop",
            Path("C:/AgentIA"),
        ]:
            if defaut.exists() and defaut.is_dir():
                dossiers.append(defaut.resolve())
    uniques: list[Path] = []
    for d in dossiers:
        if d not in uniques:
            uniques.append(d)
    return uniques


def chemin_dans_dossiers_autorises(cible: Path, dossiers: list[Path]) -> bool:
    try:
        res = cible.resolve()
    except Exception:
        return False
    for base in dossiers:
        try:
            res.relative_to(base)
            return True
        except ValueError:
            continue
    return False


def extraire_texte_fichier_autonome(chemin_str: str, max_chars: int = 9000) -> str:
    chemin = Path(chemin_str)
    if not chemin.exists() or not chemin.is_file():
        return ""
    ext = chemin.suffix.lower()
    if ext == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(chemin))
            morceaux = []
            for idx, page in enumerate(reader.pages[:25], start=1):
                t = (page.extract_text() or "").strip()
                if t:
                    morceaux.append(f"[Page {idx}] {t}")
                if sum(len(m) for m in morceaux) >= max_chars:
                    break
            texte = "\n".join(morceaux)
            if texte.strip():
                return texte[:max_chars]
        except Exception:
            pass
        try:
            import fitz

            doc = fitz.open(str(chemin))
            morceaux = []
            for idx in range(min(len(doc), 25)):
                t = (doc[idx].get_text() or "").strip()
                if t:
                    morceaux.append(f"[Page {idx + 1}] {t}")
                if sum(len(m) for m in morceaux) >= max_chars:
                    break
            doc.close()
            texte = "\n".join(morceaux)
            if texte.strip():
                return texte[:max_chars]
        except Exception:
            pass
        return "[PDF detecte mais extraction texte indisponible sans lecteur PDF Python installe.]"
    try:
        return chemin.read_text(encoding="utf-8", errors="replace")[:max_chars]
    except Exception as exc:
        return f"[Erreur lecture fichier : {exc}]"


def trouver_fichiers_sur_pc(
    conn_db: sqlite3.Connection,
    requete: str,
    dossiers_session: list[str] | None = None,
    max_resultats: int = 8,
) -> list[Path]:
    mots = [
        m.lower()
        for m in re.findall(r"[\wÀ-ÿ]{3,}", requete or "")
        if m.lower()
        not in {
            "trouve",
            "cherche",
            "ouvre",
            "explique",
            "approfondis",
            "renomme",
            "fichier",
            "fichiers",
            "document",
            "documents",
            "cours",
            "avec",
            "pour",
            "dans",
            "sur",
            "mon",
            "mes",
            "le",
            "la",
            "les",
            "des",
            "une",
            "qui",
            "quoi",
        }
    ]
    trouves: list[Path] = []
    vus: set[str] = set()

    try:
        if mots:
            clauses = []
            params: list[str] = []
            for mot in mots[:6]:
                clauses.append("(chemin_fichier LIKE ? OR contenu LIKE ?)")
                params.extend([f"%{mot}%", f"%{mot}%"])
            rows = conn_db.execute(
                "SELECT DISTINCT chemin_fichier FROM index_rag WHERE "
                + " OR ".join(clauses)
                + " LIMIT 30",
                params,
            ).fetchall()
            for r in rows:
                if r and r[0]:
                    p_cand = Path(r[0])
                    if p_cand.exists() and p_cand.is_file():
                        cle = str(p_cand.resolve()).lower()
                        if cle not in vus:
                            vus.add(cle)
                            trouves.append(p_cand.resolve())
    except Exception:
        pass

    extensions_ok = {
        ".pdf",
        ".txt",
        ".md",
        ".csv",
        ".py",
        ".cpp",
        ".c",
        ".h",
        ".sh",
        ".json",
        ".docx",
    }
    dossiers = dossiers_autorises_cloud(dossiers_session)
    scores: list[tuple[int, Path]] = []

    for base in dossiers:
        for root, dirs, files in os.walk(base):
            dirs[:] = [
                d
                for d in dirs
                if d.lower()
                not in {
                    ".git",
                    "__pycache__",
                    "venv",
                    ".venv",
                    "node_modules",
                    "appdata",
                }
            ]
            for fname in files:
                fp = Path(root) / fname
                if fp.suffix.lower() not in extensions_ok:
                    continue
                nom_l = fname.lower()
                chemin_l = str(fp).lower()
                score = sum(1 for m in mots if m in nom_l or m in chemin_l)
                if score > 0 or not mots:
                    scores.append((score, fp.resolve()))

    scores.sort(key=lambda item: item[0], reverse=True)
    for _sc, fp in scores:
        cle = str(fp).lower()
        if cle not in vus:
            vus.add(cle)
            trouves.append(fp)
        if len(trouves) >= max_resultats:
            break

    return trouves[:max_resultats]


def renommer_fichier_securise(
    ancien_chemin_str: str,
    nouveau_nom_ou_chemin: str,
    dossiers_session: list[str] | None = None,
) -> str:
    dossiers = dossiers_autorises_cloud(dossiers_session)
    ancien = Path(ancien_chemin_str)
    if not ancien.exists() or not ancien.is_file():
        return f"Fichier introuvable : {ancien_chemin_str}"
    if not chemin_dans_dossiers_autorises(ancien, dossiers):
        return f"Action refusee : le fichier '{ancien.name}' est hors des dossiers autorises."

    cible_brute = (nouveau_nom_ou_chemin or "").strip().strip("\"'")
    if not cible_brute:
        return "Nouveau nom de fichier invalide."

    cible_path = Path(cible_brute)
    if str(cible_path.parent) in {".", ""}:
        nouveau = ancien.parent / cible_path.name
    else:
        nouveau = (
            cible_path if cible_path.is_absolute() else (ancien.parent / cible_path)
        )

    if not nouveau.suffix and ancien.suffix:
        nouveau = nouveau.with_suffix(ancien.suffix)

    if not chemin_dans_dossiers_autorises(nouveau, dossiers):
        return f"Action refusee : la destination '{nouveau}' est hors des dossiers autorises."

    if nouveau.exists():
        return f"Renommage annule : un fichier nomme '{nouveau.name}' existe deja."

    try:
        ancien.rename(nouveau)
        return f"Fichier renomme avec succes : '{ancien.name}' -> '{nouveau.name}' ({nouveau})"
    except Exception as exc:
        return f"Erreur lors du renommage : {exc}"


def rechercher_web_cloud(requete: str, max_resultats: int = 5) -> str:
    """Recherche rapide via l'API instantanee DuckDuckGo en mode Cloud."""
    requete = " ".join((requete or "").strip().split())
    if not requete:
        return "Aucune requete de recherche fournie."

    url = (
        "https://api.duckduckgo.com/"
        f"?q={quote_plus(requete)}&format=json&no_html=1&skip_disambig=1"
    )
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "HermesIA-Web/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return f"Recherche web indisponible ({exc})."

    lignes: list[str] = []
    if data.get("AbstractText"):
        titre = data.get("Heading") or "Resume"
        lignes.append(f"- {titre} : {data['AbstractText']}")

    for item in data.get("RelatedTopics", []):
        if isinstance(item, dict) and item.get("Text"):
            lignes.append(f"- {item['Text']}")
        if len(lignes) >= max_resultats:
            break

    if not lignes:
        return f"Aucun resultat concis trouve pour '{requete}'."

    return "\n".join(lignes[:max_resultats])


def executer_outil_cloud(
    conn_db: sqlite3.Connection,
    nom_outil: str,
    argument: str = "",
    dossiers_session: list[str] | None = None,
) -> tuple[str, bool]:
    outil = (nom_outil or "").strip().lower()
    arg = (argument or "").strip()

    if outil == "nouvelle_conversation":
        return "Nouvelle conversation preparee.", True

    if outil == "memoriser_regle":
        if not arg:
            return "Aucune regle fournie a memoriser.", False
        ok = enregistrer_memoire_regle(conn_db, arg, mode_origine="Cloud")
        return (
            f"Regle memorisee : {arg}"
            if ok
            else "Impossible d'enregistrer cette regle."
        ), False

    if outil == "rechercher_fichier":
        if not arg:
            return "Precise un mot-cle ou un nom de fichier a rechercher.", False
        fichiers = trouver_fichiers_sur_pc(
            conn_db, arg, dossiers_session=dossiers_session, max_resultats=8
        )
        if not fichiers:
            return f"Aucun fichier trouve sur le PC pour '{arg}'.", False
        return "Fichiers trouves sur le PC :\n" + "\n".join(
            f"- {str(f)}" for f in fichiers
        ), False

    if outil == "lire_fichier":
        fichiers = trouver_fichiers_sur_pc(
            conn_db, arg, dossiers_session=dossiers_session, max_resultats=3
        )
        if not fichiers:
            return f"Aucun document trouve sur le PC pour : {arg}", False
        cible = fichiers[0]
        contenu = extraire_texte_fichier_autonome(str(cible), max_chars=8500)
        autres = [str(f) for f in fichiers[1:]]
        liste_autres = (
            "\nAutres fichiers pertinents trouves :\n"
            + "\n".join(f"- {a}" for a in autres)
            if autres
            else ""
        )
        return (
            f"Fichier ouvert : {cible}\n\nContenu extrait :\n{contenu}{liste_autres}"
        ), False

    if outil == "renommer_fichier":
        if "=>" in arg:
            ancien_part, nouveau_part = arg.split("=>", 1)
        elif "|" in arg:
            ancien_part, nouveau_part = arg.split("|", 1)
        else:
            return (
                "Precise le fichier actuel et le nouveau nom (ex. ancien_nom => nouveau_nom).",
                False,
            )
        ancien_part = ancien_part.strip()
        nouveau_part = nouveau_part.strip()
        cand = Path(ancien_part)
        if cand.exists() and cand.is_file():
            cible_chemin = str(cand)
        else:
            matches = trouver_fichiers_sur_pc(
                conn_db, ancien_part, dossiers_session=dossiers_session, max_resultats=1
            )
            if not matches:
                return (
                    f"Impossible de localiser le fichier correspondant a '{ancien_part}'.",
                    False,
                )
            cible_chemin = str(matches[0])
        return renommer_fichier_securise(
            cible_chemin, nouveau_part, dossiers_session=dossiers_session
        ), False

    if outil == "rechercher_web":
        if not arg:
            return "Precise une requete a rechercher sur le web.", False
        resultats = rechercher_web_cloud(arg, max_resultats=5)
        return f"Resultats web pour '{arg}' :\n{resultats}", False

    return f"Action non autorisee ou inconnue : {outil}", False


def analyser_et_executer_action_cloud(
    conn_db: sqlite3.Connection,
    texte_reponse: str,
    dossiers_session: list[str] | None = None,
) -> tuple[bool, str, bool]:
    for ligne in (texte_reponse or "").splitlines():
        s = ligne.strip()
        if s.upper().startswith("ACTION:"):
            contenu_action = s.split(":", 1)[1].strip()
            if "|" in contenu_action:
                nom_outil, argument = contenu_action.split("|", 1)
            else:
                nom_outil, argument = contenu_action, ""
            resultat, reset_conv = executer_outil_cloud(
                conn_db, nom_outil, argument, dossiers_session=dossiers_session
            )
            return True, resultat, reset_conv
    return False, texte_reponse, False


def lire_version_locale(dossier_app: str = "C:/AgentIA") -> dict:
    p_ver = Path(dossier_app) / "version.json"
    if not p_ver.exists():
        return {"version": "1.0.0", "notes": "", "url_version": "", "url_base_raw": ""}
    try:
        return json.loads(p_ver.read_text(encoding="utf-8"))
    except Exception:
        return {"version": "1.0.0", "notes": "", "url_version": "", "url_base_raw": ""}


def _tuple_version(v_str: str) -> tuple[int, ...]:
    morceaux = []
    for part in str(v_str or "0").strip().split("."):
        chiffres = "".join(c for c in part if c.isdigit())
        morceaux.append(int(chiffres) if chiffres else 0)
    return tuple(morceaux)


def verifier_mise_a_jour_cloud(dossier_app: str = "C:/AgentIA", timeout_sec: float = 3.0) -> dict | None:
    """Verifie uniquement en mode Cloud si une version plus recente est publiee."""
    local_info = lire_version_locale(dossier_app)
    url_ver = (local_info.get("url_version") or "").strip()
    if not url_ver or "TON_UTILISATEUR" in url_ver:
        return None
    try:
        req = urllib.request.Request(url_ver, headers={"User-Agent": "HermesIA-Updater"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            distant = json.loads(resp.read().decode("utf-8"))
        v_loc = str(local_info.get("version", "1.0.0"))
        v_dist = str(distant.get("version", v_loc))
        if _tuple_version(v_dist) > _tuple_version(v_loc):
            return {
                "version_locale": v_loc,
                "version_distante": v_dist,
                "notes": str(distant.get("notes", "")),
            }
    except Exception:
        return None
    return None