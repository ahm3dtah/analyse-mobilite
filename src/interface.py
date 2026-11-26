"""
Interface graphique du projet « Estimation des modalités de mobilité ».

Lancement (depuis la racine du projet) :
    .\.venv\Scripts\python.exe -m streamlit run src/interface.py

Enchaîne les étapes du sujet pour une zone géographique :
    1. Collecte    : téléchargement des images Mapillary autour d'un point GPS
    2. Filtrage    : conservation des scènes de circulation (CLIP / BLIP-2)
    3. Détection   : comptage des modes de transport avec YOLO
    4. Filtrage des détections : véhicules garés, cyclistes, passagers, doublons
    5. Statistiques: répartition modale et graphiques
    6. Comparaison : mise en regard de plusieurs zones

Chaque zone a son dossier resultats/<zone>/ :
    images/             images téléchargées (+ images.csv : position, date)
    images_valides/     images conservées par le filtrage (+ filtrage_log.csv)
    annotees/           images annotées par YOLO
    report_brut.csv     comptage YOLO brut par image
    objets.csv          une ligne par objet détecté (classe, confiance, boîte)
    report.csv          comptage final après filtrage des détections
    objets_filtres.csv  décision et raison pour chaque objet
    zone.json           paramètres de la zone
"""

import json
import os
import re
import shutil

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image

import filtrage_detections as fd
from analyse import COLONNES, charger_yolo, detecter_images, statistiques
from collecte import lire_token, telecharger_images
from filtrage import EXTENSIONS_IMAGES, SEUIL_CLIP, FiltreImages, filtrer_images

RACINE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DOSSIER_RESULTATS = os.path.join(RACINE, "resultats")

st.set_page_config(page_title="Analyse de la mobilité", page_icon="🚦", layout="wide")


# =============================================================================
# Fonctions utilitaires
# =============================================================================

def nom_dossier(zone):
    """Nom de zone -> nom de dossier sans caractères problématiques."""
    return re.sub(r"[^\w-]+", "_", zone.strip()).strip("_") or "zone"


def chemins(zone):
    base = os.path.join(DOSSIER_RESULTATS, nom_dossier(zone))
    return {
        "base": base,
        "images": os.path.join(base, "images"),
        "valides": os.path.join(base, "images_valides"),
        "annotees": os.path.join(base, "annotees"),
        "report_brut": os.path.join(base, "report_brut.csv"),
        "objets": os.path.join(base, "objets.csv"),
        "report": os.path.join(base, "report.csv"),
        "objets_filtres": os.path.join(base, "objets_filtres.csv"),
        "meta": os.path.join(base, "images", "images.csv"),
        "log_filtrage": os.path.join(base, "images_valides", "filtrage_log.csv"),
        "zone": os.path.join(base, "zone.json"),
    }


def lister_images(dossier):
    if not os.path.isdir(dossier):
        return []
    return sorted(f for f in os.listdir(dossier) if f.lower().endswith(EXTENSIONS_IMAGES))


def zones_existantes():
    if not os.path.isdir(DOSSIER_RESULTATS):
        return []
    return sorted(d for d in os.listdir(DOSSIER_RESULTATS)
                  if os.path.isdir(os.path.join(DOSSIER_RESULTATS, d)))


def lire_zone(p):
    if os.path.exists(p["zone"]):
        with open(p["zone"], encoding="utf-8") as f:
            return json.load(f)
    return {}


def ecrire_zone(p, **valeurs):
    infos = lire_zone(p) | valeurs
    os.makedirs(p["base"], exist_ok=True)
    with open(p["zone"], "w", encoding="utf-8") as f:
        json.dump(infos, f, ensure_ascii=False, indent=2)


@st.cache_resource(show_spinner="Chargement du modèle de filtrage...")
def modele_filtrage(nom):
    return FiltreImages(nom)


@st.cache_resource(show_spinner="Chargement de YOLO...")
def modele_yolo(nom):
    return charger_yolo(nom)


@st.cache_data(show_spinner=False)
def miniature(chemin, date_modif, taille=360):
    """date_modif sert à invalider le cache si l'image change sur le disque."""
    with Image.open(chemin) as img:
        img = img.convert("RGB")
        img.thumbnail((taille, taille))
        return img


def galerie(elements, nb_colonnes, max_images=60):
    """elements : liste de (chemin, légende)."""
    if not elements:
        st.info("Aucune image.")
        return
    if len(elements) > max_images:
        st.caption(f"Affichage des {max_images} premières images sur {len(elements)}.")
    colonnes = st.columns(nb_colonnes)
    for k, (chemin, legende) in enumerate(elements[:max_images]):
        with colonnes[k % nb_colonnes]:
            if os.path.exists(chemin):
                st.image(miniature(chemin, os.path.getmtime(chemin)), width="stretch")
            st.caption(legende)


def report_final(p):
    """Rapport filtré s'il existe, sinon comptage YOLO brut (ou None)."""
    if os.path.exists(p["report"]):
        return p["report"], "après filtrage des détections"
    if os.path.exists(p["report_brut"]):
        return p["report_brut"], "comptage YOLO brut (détections non filtrées)"
    return None, None


def score_route(detail):
    m = re.search(r"route=(\d+)%", str(detail))
    return int(m.group(1)) if m else None


def graphique_barres(serie, titre, ylabel):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(serie.index, serie.values, color="#3b6ea8")
    for i, v in enumerate(serie.values):
        ax.text(i, v, f"{v:g}", ha="center", va="bottom", fontsize=9)
    ax.set_title(titre)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# =============================================================================
# Barre latérale : zone étudiée
# =============================================================================

st.sidebar.header("📍 Zone étudiée")
existantes = zones_existantes()
choix = st.sidebar.selectbox("Zone", ["➕ Nouvelle zone", *existantes])
zone = st.sidebar.text_input("Nom de la zone", "Clermont_Carrefour_des_pistes") \
    if choix == "➕ Nouvelle zone" else choix
P = chemins(zone)
infos = lire_zone(P)

lat = st.sidebar.number_input("Latitude", -90.0, 90.0, float(infos.get("latitude", 45.800413)),
                              format="%.6f")
lon = st.sidebar.number_input("Longitude", -180.0, 180.0, float(infos.get("longitude", 3.108813)),
                              format="%.6f")
rayon = st.sidebar.slider("Rayon (m)", 50, 500, int(infos.get("rayon_m", 200)), 25)
max_images = st.sidebar.number_input("Nombre maximal d'images", 1, 2000,
                                     int(infos.get("max_images", 50)))

st.sidebar.divider()
st.sidebar.subheader("État d'avancement")
n_img, n_val = len(lister_images(P["images"])), len(lister_images(P["valides"]))
st.sidebar.write(f"{'✅' if n_img else '⬜'} Collecte : {n_img} images")
st.sidebar.write(f"{'✅' if os.path.exists(P['log_filtrage']) else '⬜'} Filtrage : {n_val} conservées")
st.sidebar.write(f"{'✅' if os.path.exists(P['report_brut']) else '⬜'} Détection YOLO")
st.sidebar.write(f"{'✅' if os.path.exists(P['report']) else '⬜'} Filtrage des détections")
st.sidebar.caption(f"Dossier : `{P['base']}`")


# =============================================================================
# Page principale
# =============================================================================

st.title("🚦 Estimation des modalités de mobilité à partir d'images")
st.caption("Images Mapillary → filtrage des scènes de circulation → détection YOLO → statistiques")

onglets = st.tabs(["1. Collecte", "2. Filtrage des images", "3. Détection",
                   "4. Filtrage des détections", "5. Statistiques", "6. Comparaison des zones"])

# --- 1. Collecte -------------------------------------------------------------
with onglets[0]:
    st.subheader("Téléchargement des images Mapillary")
    token = lire_token()
    if not token:
        token = st.text_input("Jeton Mapillary (absent du fichier .env)", type="password")
        st.caption("Pour ne plus le saisir : ajouter `MAPILLARY_TOKEN=...` dans le fichier `.env` "
                   "à la racine du projet (ce fichier n'est pas envoyé sur GitHub).")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("⬇️ Télécharger les images", type="primary", disabled=not token):
            barre = st.progress(0.0, text="Recherche des images autour du point...")

            def suivre(i, total, image_id):
                barre.progress(i / total, text=f"{i}/{total} — image {image_id}")

            try:
                res = telecharger_images(lat, lon, P["images"], rayon, int(max_images), token, suivre)
                ecrire_zone(P, nom=zone, latitude=lat, longitude=lon, rayon_m=rayon,
                            max_images=int(max_images))
                barre.empty()
                if res:
                    st.success(f"{len(res)} images disponibles dans `{P['images']}`")
                else:
                    st.warning("Aucune image Mapillary dans ce rayon : essayer un autre point "
                               "ou un rayon plus grand.")
            except Exception as e:
                barre.empty()
                st.error(f"Échec du téléchargement : {e}")

    with col2:
        with st.expander("…ou utiliser un dossier d'images déjà téléchargées"):
            source = st.text_input("Dossier existant").strip().strip('"')
            if st.button("Importer ces images"):
                imgs = lister_images(source)
                if not imgs:
                    st.error("Aucune image .jpg / .png dans ce dossier.")
                else:
                    os.makedirs(P["images"], exist_ok=True)
                    for f in imgs:
                        shutil.copy2(os.path.join(source, f), P["images"])
                    ecrire_zone(P, nom=zone, source=source)
                    st.success(f"{len(imgs)} images importées.")
                    st.rerun()

    if os.path.exists(P["meta"]):
        meta = pd.read_csv(P["meta"], sep=";")
        st.write(f"**{len(meta)} images** localisées autour du point :")
        st.map(meta, latitude="latitude", longitude="longitude", size=4)
        if meta["captured_at"].notna().any():
            dates = pd.to_datetime(meta["captured_at"], unit="ms", errors="coerce")
            st.caption(f"Prises de vue du {dates.min():%d/%m/%Y} au {dates.max():%d/%m/%Y}")
    imgs = lister_images(P["images"])
    if imgs:
        with st.expander(f"Aperçu des images ({len(imgs)})"):
            galerie([(os.path.join(P["images"], f), f) for f in imgs], 5, 20)

# --- 2. Filtrage -------------------------------------------------------------
with onglets[1]:
    st.subheader("Filtrage des scènes de circulation")
    st.write("Conserve les images prises depuis la voie de circulation ; écarte les parkings, "
             "les vues d'intérieur et les vues inexploitables.")
    c1, c2, c3 = st.columns(3)
    modele = c1.selectbox("Modèle", ["auto", "clip", "blip2"],
                          help="auto = BLIP-2 si GPU disponible, sinon CLIP. "
                               "BLIP-2 sur CPU : très lent, ~15 Go de RAM.")
    seuil = c2.slider("Seuil « route » (CLIP)", 0.0, 1.0, SEUIL_CLIP, 0.05)
    nb_col = c3.slider("Images par ligne", 2, 6, 4, key="col_filtrage")

    if st.button("▶ Lancer le filtrage", type="primary", disabled=not lister_images(P["images"])):
        filtre = modele_filtrage(modele)
        filtre.seuil = seuil
        if os.path.isdir(P["valides"]):
            shutil.rmtree(P["valides"])  # repartir de zéro si on change de seuil
        barre = st.progress(0.0, text="Filtrage en cours...")
        filtrer_images(P["images"], P["valides"], filtre,
                       progression=lambda i, n, nom, d, det: barre.progress(i / n, f"{i}/{n} — {nom} : {d}"))
        barre.empty()
        ecrire_zone(P, filtrage={"modele": filtre.modele, "seuil": seuil})
        st.rerun()

    if os.path.exists(P["log_filtrage"]):
        log = pd.read_csv(P["log_filtrage"], sep=";")
        log.columns = ["image", "decision", "detail"]
        log["score_route"] = log["detail"].map(score_route)
        g, r = log[log.decision == "conservee"], log[log.decision == "rejetee"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Analysées", len(log))
        m2.metric("Conservées", len(g), f"{len(g) / len(log):.0%}")
        m3.metric("Rejetées", len(r), f"{len(r) / len(log):.0%}", delta_color="off")

        ordre = st.radio("Ordre", ["Proches du seuil d'abord (cas douteux)", "Nom"], horizontal=True)

        def trier(d):
            if ordre.startswith("Proches") and d["score_route"].notna().any():
                return d.iloc[(d["score_route"] - seuil * 100).abs().argsort()]
            return d.sort_values("image")

        t1, t2, t3 = st.tabs([f"✅ Conservées ({len(g)})", f"❌ Rejetées ({len(r)})", "📄 Journal"])
        with t1:
            galerie([(os.path.join(P["images"], x.image), f"**{x.image}**  \n{x.detail}")
                     for x in trier(g).itertuples()], nb_col)
        with t2:
            galerie([(os.path.join(P["images"], x.image), f"**{x.image}**  \n{x.detail}")
                     for x in trier(r).itertuples()], nb_col)
        with t3:
            st.dataframe(log, width="stretch", hide_index=True)


# --- 3. Détection ------------------------------------------------------------
with onglets[2]:
    st.subheader("Détection des modes de transport (YOLO)")
    c1, c2, c3 = st.columns(3)
    nom_yolo = c1.selectbox("Modèle YOLO", ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt"],
                            help="n = rapide, m = plus précis mais plus lent")
    conf = c2.slider("Confiance minimale", 0.1, 0.9, 0.5, 0.05)
    source_det = c3.radio("Images analysées", ["Images filtrées", "Toutes les images"])
    dossier_det = P["valides"] if source_det == "Images filtrées" else P["images"]

    if st.button("▶ Lancer la détection", type="primary", disabled=not lister_images(dossier_det)):
        yolo = modele_yolo(nom_yolo)
        for ancien in (P["report"], P["objets_filtres"]):  # résultats devenus obsolètes
            if os.path.exists(ancien):
                os.remove(ancien)
        barre = st.progress(0.0, text="Détection en cours...")
        detecter_images(dossier_det, P["report_brut"], yolo, conf, P["annotees"],
                        progression=lambda i, n, nom, c: barre.progress(i / n, f"{i}/{n} — {nom}"),
                        fichier_objets=P["objets"])
        barre.empty()
        ecrire_zone(P, detection={"modele": nom_yolo, "confiance": conf, "source": source_det,
                                  "dossier": dossier_det})
        st.rerun()

    if not lister_images(dossier_det):
        st.info("Aucune image à analyser : faire d'abord la collecte (et le filtrage).")

    if os.path.exists(P["report_brut"]):
        rep = pd.read_csv(P["report_brut"])
        st.write(f"**Comptage YOLO brut** — {len(rep)} images analysées")
        st.dataframe(rep, width="stretch", hide_index=True, height=250)
        annot = [(os.path.join(P["annotees"], x.image),
                  f"**{x.image}**  \n" + ", ".join(f"{c}={getattr(x, c)}" for c in COLONNES if getattr(x, c)))
                 for x in rep.itertuples()]
        with st.expander("Images annotées"):
            galerie(annot, 3, 30)

# --- 4. Filtrage des détections ----------------------------------------------
with onglets[3]:
    st.subheader("Filtrage des détections (cas limites)")
    st.write(
        "Corrige le comptage objet par objet : doublons, **cyclistes et motards** (comptés en "
        "vélo / moto et non en piéton), **vélos poussés à la main**, **passagers** visibles "
        "dans un véhicule, **deux-roues et véhicules stationnés** (comptés à part)."
    )
    c1, c2 = st.columns(2)
    avec_stationnement = c1.checkbox("Détecter les véhicules garés (CLIP)", True,
                                     help="Plus lent : chaque voiture / camion est analysé.")
    fd.SEUIL_STATIONNE = c2.slider("Seuil « garé »", 0.05, 0.95, fd.SEUIL_STATIONNE, 0.05,
                                   help="Plus bas = plus de véhicules exclus comme garés.")

    infos_det = lire_zone(P).get("detection", {})
    dossier_fd = infos_det.get("dossier", P["valides"])
    if st.button("▶ Filtrer les détections", type="primary",
                 disabled=not os.path.exists(P["objets"])):
        barre = st.progress(0.0, text="Filtrage des détections...")
        fd.filtrer_detections(P["objets"], dossier_fd, P["report"], P["objets_filtres"],
                              avec_stationnement,
                              progression=lambda i, n, nom: barre.progress(i / n, f"{i}/{n} — {nom}"),
                              fichier_report_brut=P["report_brut"])
        barre.empty()
        ecrire_zone(P, filtrage_detections={"stationnement": avec_stationnement,
                                            "seuil_stationne": fd.SEUIL_STATIONNE})
        st.rerun()
    if not os.path.exists(P["objets"]):
        st.info("Lancer d'abord la détection.")

    if os.path.exists(P["objets_filtres"]):
        journal = pd.read_csv(P["objets_filtres"]).fillna("")
        brut, final = pd.read_csv(P["report_brut"]), pd.read_csv(P["report"])
        st.write("**Avant / après** (objets comptés comme en circulation)")
        avant_apres = pd.DataFrame({"brut (YOLO)": brut[COLONNES].sum(),
                                    "après filtrage": final[COLONNES].sum()})
        avant_apres["écart"] = avant_apres["après filtrage"] - avant_apres["brut (YOLO)"]
        a, b = st.columns([1, 1])
        a.dataframe(avant_apres, width="stretch")
        exclus = journal[journal.decision == "exclu"]
        b.dataframe(exclus.groupby("categorie_finale").size().rename("objets exclus"),
                    width="stretch")

        st.write("**Vérification visuelle** — vert : compté · orange : garé · rouge : autre exclusion")
        ordre_fd = st.radio("Images", ["Avec exclusions d'abord", "Toutes"], horizontal=True)
        noms = list(journal["image"].unique())
        if ordre_fd.startswith("Avec"):
            noms = sorted(noms, key=lambda n: -(exclus["image"] == n).sum())
        nb = st.slider("Nombre d'images", 3, 60, 9, 3)
        cols = st.columns(3)
        for k, nom in enumerate(noms[:nb]):
            objs = journal[journal.image == nom].to_dict("records")
            with cols[k % 3]:
                st.image(fd.dessiner_decisions(os.path.join(dossier_fd, nom), objs), width="stretch")
                details = [f"{o['classe']} → {o['categorie_finale']}"
                           + (f" ({o['raison']})" if o["raison"] else "") for o in objs
                           if o["decision"] == "exclu" or o["raison"]]
                st.caption(f"**{nom}**  \n" + "  \n".join(details))
        with st.expander("Journal complet (une ligne par objet)"):
            st.dataframe(journal, width="stretch", hide_index=True)

# --- 5. Statistiques ---------------------------------------------------------
with onglets[4]:
    st.subheader(f"Statistiques — {zone}")
    fichier, origine = report_final(P)
    if not fichier:
        st.info("Lancer d'abord la détection.")
    else:
        st.caption(f"Source : `{os.path.basename(fichier)}` ({origine})")
        rep = pd.read_csv(fichier)
        res = statistiques(rep)
        cols = st.columns(len(COLONNES))
        for c, cat in zip(cols, COLONNES):
            c.metric(cat.capitalize(), int(res.loc[cat, "total"]), f"{res.loc[cat, 'part_%']} %",
                     delta_color="off")
        stationnes = [c for c in fd.COLONNES_STATIONNES if c in rep.columns]
        if stationnes:
            st.caption("Exclus du comptage : " + " · ".join(
                f"{c.replace('_', ' ')} = {int(rep[c].sum())}" for c in stationnes))

        g1, g2 = st.columns(2)
        g1.pyplot(graphique_barres(res["part_%"], "Répartition modale", "% des objets détectés"))
        g2.pyplot(graphique_barres(res["images_avec_%"], "Présence dans les images",
                                   "% d'images avec au moins un objet"))
        st.dataframe(res, width="stretch")
        st.caption("part_% : part de chaque catégorie parmi tous les objets comptés · "
                   "moyenne : objets par image · images_avec_% : images contenant la catégorie")
        with open(fichier, "rb") as f:
            st.download_button("Télécharger report.csv", f, file_name=f"report_{nom_dossier(zone)}.csv")

# --- 6. Comparaison ----------------------------------------------------------
with onglets[5]:
    st.subheader("Comparaison des zones")
    pretes = {z: report_final(chemins(z)) for z in zones_existantes()}
    pretes = {z: v for z, v in pretes.items() if v[0]}
    if len(pretes) < 2:
        st.info("Il faut au moins deux zones analysées (détection faite) pour les comparer. "
                f"Zones prêtes : {', '.join(pretes) or 'aucune'}.")
    else:
        sel = st.multiselect("Zones", list(pretes), default=list(pretes))
        if sel:
            parts = pd.DataFrame({z: statistiques(pd.read_csv(pretes[z][0]))["part_%"] for z in sel})
            fig, ax = plt.subplots(figsize=(9, 4))
            parts.plot.bar(ax=ax, rot=0)
            ax.set_ylabel("% des objets comptés")
            ax.set_title("Répartition modale par zone")
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig)
            st.dataframe(parts, width="stretch")
            st.caption(" · ".join(f"{z} : {pretes[z][1]}" for z in sel))
