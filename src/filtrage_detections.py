"""
Second filtrage, appliqué APRÈS la détection YOLO, objet par objet.

Le premier filtrage (src/filtrage.py) écarte des images entières (parkings,
intérieurs...). Il reste, dans les images conservées, des objets qui ne
représentent pas un déplacement ou qui sont mal comptés. Ce module corrige
le comptage avec les règles suivantes, appliquées dans cet ordre :

  1. Doublons     : YOLO détecte parfois le même véhicule deux fois (ex. « car »
                    et « truck » sur la même boîte). Si deux boîtes de véhicules
                    se recouvrent à plus de SEUIL_DOUBLON (IoU), on garde la
                    plus confiante.
  2. Cyclistes / motards : une personne placée au-dessus d'un vélo ou d'une
                    moto est son conducteur. Le mode de transport est alors le
                    vélo (ou la moto) : la personne n'est PAS comptée comme piéton.
  3. Passagers    : une personne dont la boîte est presque entièrement dans
                    celle d'une voiture, d'un bus ou d'un camion est à bord :
                    elle n'est pas comptée comme piéton.
  4. Deux-roues sans conducteur : si une personne marche collée au vélo (ou
                    à la moto), elle le pousse : le déplacement est compté une
                    seule fois, en vélo (ou moto), pas en piéton. Sinon, le
                    deux-roues est stationné et compté à part.
  5. Véhicules stationnés : chaque voiture / camion est découpé (avec une
                    marge pour voir le trottoir et la voie) et classé par CLIP
                    entre « roule sur la voie » et « garé (bord de rue, trottoir,
                    parking) ». Compté à part s'il est jugé garé.

Sorties :
  - report.csv : nombre d'objets EN CIRCULATION de chaque catégorie par image
                 (mêmes colonnes que le comptage brut) + colonnes des objets
                 stationnés, pour la transparence ;
  - objets_filtres.csv : une ligne par objet avec la décision et sa raison,
                 pour vérifier les règles sur un échantillon.

Limites (à dire à l'oral) : une seule photo ne montre pas le mouvement. Une
voiture arrêtée à un feu peut être jugée garée, et une voiture garée en double
file peut être jugée en circulation. Les règles 2 à 4 reposent uniquement sur
la position des boîtes.
"""

import os

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

SEUIL_DOUBLON = 0.7       # IoU au-delà duquel deux boîtes de véhicules sont un doublon
SEUIL_PASSAGER = 0.8      # part de la boîte « personne » incluse dans un véhicule
# Probabilité CLIP « garé » au-delà de laquelle on exclut. Réglé sur un petit
# échantillon de San Francisco (11 voitures) : à 0.25, 3 voitures garées sur 5
# sont exclues et aucune voiture en circulation. À revérifier sur plus d'images.
SEUIL_STATIONNE = 0.25
TAILLE_MIN_CLIP = 40      # en dessous (pixels), le véhicule est trop petit pour CLIP
MARGE_CONTEXTE = 0.3      # marge autour de la boîte pour voir trottoir / voie

VEHICULES = {"car", "truck", "bus"}
DEUX_ROUES = {"bicycle", "motorcycle"}
NOM_CLIP = "openai/clip-vit-base-patch32"
# Le premier libellé = en circulation, les suivants = garé (leurs probabilités
# sont additionnées). Formulations retenues après comparaison de plusieurs jeux.
LIBELLES_STATIONNEMENT = [
    "a car driving in the traffic lane ahead",
    "a car parked at the curb, seen from the side",
    "a row of parked cars along the sidewalk",
]

# Colonnes du rapport final : mêmes catégories que le comptage brut
COLONNES_CIRCULATION = ["pietons", "velos", "motos", "voitures", "bus", "camions"]
COLONNES_STATIONNES = ["velos_stationnes", "motos_stationnees", "vehicules_stationnes"]
CATEGORIE = {"person": "pietons", "bicycle": "velos", "motorcycle": "motos",
             "car": "voitures", "bus": "bus", "truck": "camions"}


# --- Géométrie des boîtes ----------------------------------------------------

def _aire(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _intersection(a, b):
    return _aire((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a, b):
    inter = _intersection(a, b)
    union = _aire(a) + _aire(b) - inter
    return inter / union if union else 0.0


def est_sur_deux_roues(personne, roue):
    """
    Vrai si la personne est le conducteur du deux-roues : son centre horizontal
    est au-dessus du vélo/moto, sa tête est plus haute que le haut du deux-roues
    et ses pieds descendent dans la moitié haute du deux-roues au moins.
    """
    px = (personne[0] + personne[2]) / 2
    h_roue = roue[3] - roue[1]
    # Les pieds d'un piéton qui pousse son vélo touchent le sol au niveau des
    # roues ; ceux d'un cycliste restent au-dessus du bas des roues.
    return (roue[0] <= px <= roue[2]
            and personne[1] < roue[1]
            and personne[3] > roue[1] + 0.25 * h_roue
            and personne[3] < roue[3] - 0.05 * h_roue)


def est_a_cote(personne, roue):
    """
    Vrai si la personne marche à côté du deux-roues (elle le pousse) : les
    boîtes se touchent ou presque horizontalement et les pieds de la
    personne sont au niveau du bas des roues.
    """
    h_roue = roue[3] - roue[1]
    ecart = max(roue[0] - personne[2], personne[0] - roue[2], 0)
    return ecart < 0.3 * (roue[2] - roue[0]) and abs(personne[3] - roue[3]) < 0.25 * h_roue


# --- Classification « garé / en circulation » par CLIP -----------------------

_clip = {}


def _charger_clip():
    if not _clip:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        _clip["torch"] = torch
        _clip["processor"] = CLIPProcessor.from_pretrained(NOM_CLIP)
        _clip["model"] = CLIPModel.from_pretrained(NOM_CLIP).eval()
    return _clip


def _decoupe(image, b, marge=MARGE_CONTEXTE):
    """Découpe la boîte b avec une marge de contexte autour."""
    w, h = b[2] - b[0], b[3] - b[1]
    return image.crop((max(0, b[0] - marge * w), max(0, b[1] - marge * h),
                       min(image.width, b[2] + marge * w), min(image.height, b[3] + marge * h)))


def probas_stationnement(image, boites):
    """Probabilité « garé » (somme des libellés garés) pour chaque boîte."""
    if not boites:
        return []
    c = _charger_clip()
    decoupes = [_decoupe(image, b) for b in boites]
    entree = c["processor"](text=LIBELLES_STATIONNEMENT, images=decoupes,
                            return_tensors="pt", padding=True)
    with c["torch"].no_grad():
        probas = c["model"](**entree).logits_per_image.softmax(dim=1)
    return probas[:, 1:].sum(dim=1).tolist()


# --- Filtrage d'une image ----------------------------------------------------

def filtrer_objets_image(objets, image=None, detecter_stationnement=True):
    """
    objets : liste de dicts (classe, confiance, x1, y1, x2, y2) d'une même image.
    Retourne la même liste avec, pour chaque objet : decision ('compte' ou
    'exclu'), categorie_finale, raison et score.
    """
    for o in objets:
        o["boite"] = (o["x1"], o["y1"], o["x2"], o["y2"])
        o.update(decision="compte", categorie_finale=CATEGORIE[o["classe"]], raison="", score="")

    # 1. Doublons entre véhicules (et entre deux-roues)
    for groupe in (VEHICULES, DEUX_ROUES):
        candidats = sorted((o for o in objets if o["classe"] in groupe),
                           key=lambda o: -o["confiance"])
        for i, a in enumerate(candidats):
            if a["decision"] == "exclu":
                continue
            for b in candidats[i + 1:]:
                if b["decision"] == "compte" and iou(a["boite"], b["boite"]) > SEUIL_DOUBLON:
                    b.update(decision="exclu", categorie_finale="doublon",
                             raison=f"même objet que {a['classe']} ({iou(a['boite'], b['boite']):.0%} de recouvrement)")

    personnes = [o for o in objets if o["classe"] == "person"]
    roues = [o for o in objets if o["classe"] in DEUX_ROUES and o["decision"] == "compte"]
    vehicules = [o for o in objets if o["classe"] in VEHICULES and o["decision"] == "compte"]

    # 2. Cyclistes et motards : la personne n'est pas un piéton
    for p in personnes:
        for r in roues:
            if est_sur_deux_roues(p["boite"], r["boite"]):
                mode = "vélo" if r["classe"] == "bicycle" else "moto"
                p.update(decision="exclu", categorie_finale="conducteur_" + r["classe"],
                         raison=f"personne sur un(e) {mode} : comptée dans {CATEGORIE[r['classe']]}")
                r["monte"] = True
                break

    # 3. Passagers visibles dans un véhicule
    for p in personnes:
        if p["decision"] == "exclu":
            continue
        for v in vehicules:
            part = _intersection(p["boite"], v["boite"]) / max(_aire(p["boite"]), 1)
            if part > SEUIL_PASSAGER:
                p.update(decision="exclu", categorie_finale="passager",
                         raison=f"personne à {part:.0%} dans un(e) {v['classe']}")
                break

    # 4. Deux-roues sans conducteur : poussé à la main si une personne est
    #    collée au deux-roues, sinon stationné
    for r in roues:
        if r.get("monte"):
            continue
        voisin = next((p for p in personnes if p["decision"] == "compte"
                       and est_a_cote(p["boite"], r["boite"])), None)
        if voisin:
            mode = "vélo" if r["classe"] == "bicycle" else "moto"
            voisin.update(decision="exclu", categorie_finale="pousse_" + r["classe"],
                          raison=f"personne qui pousse un(e) {mode} : comptée dans {CATEGORIE[r['classe']]}")
            r["raison"] = "poussé à la main"
        else:
            col = "velos_stationnes" if r["classe"] == "bicycle" else "motos_stationnees"
            r.update(decision="exclu", categorie_finale=col, raison="aucune personne dessus ni à côté")

    # 5. Véhicules stationnés (CLIP sur la découpe)
    if detecter_stationnement and image is not None:
        a_tester = [v for v in vehicules if v["classe"] in {"car", "truck"}
                    and min(v["x2"] - v["x1"], v["y2"] - v["y1"]) >= TAILLE_MIN_CLIP]
        for v, p_gare in zip(a_tester, probas_stationnement(image, [v["boite"] for v in a_tester])):
            v["score"] = f"garé={p_gare:.0%}"
            if p_gare > SEUIL_STATIONNE:
                v.update(decision="exclu", categorie_finale="vehicules_stationnes",
                         raison="jugé garé par CLIP")
        for v in vehicules:
            if v["classe"] in {"car", "truck"} and v not in a_tester:
                v["raison"] = "trop petit pour vérifier le stationnement"

    for o in objets:
        o.pop("boite", None)
        o.pop("monte", None)
    return objets


# --- Filtrage de toutes les détections ---------------------------------------

def filtrer_detections(fichier_objets, dossier_images, fichier_report, fichier_log,
                       detecter_stationnement=True, progression=None,
                       fichier_report_brut=None):
    """
    Applique les règles à toutes les détections de fichier_objets (produit par
    analyse.detecter_images) et écrit le rapport corrigé et le journal par objet.
    fichier_report_brut : comptage YOLO d'origine ; s'il est donné, les images
                          sans aucune détection sont ajoutées au rapport (avec 0).
    Retourne (report, journal) sous forme de DataFrames.
    """
    det = pd.read_csv(fichier_objets)
    images = sorted(det["image"].unique()) if len(det) else []
    journal, lignes = [], []

    for k, nom in enumerate(images, start=1):
        objets = det[det["image"] == nom].to_dict("records")
        image = None
        if detecter_stationnement:
            with Image.open(os.path.join(dossier_images, nom)) as img:
                image = img.convert("RGB")
        objets = filtrer_objets_image(objets, image, detecter_stationnement)
        journal.extend(objets)

        comptes = dict.fromkeys(COLONNES_CIRCULATION + COLONNES_STATIONNES, 0)
        for o in objets:
            if o["decision"] == "compte":
                comptes[o["categorie_finale"]] += 1
            elif o["categorie_finale"] in COLONNES_STATIONNES:
                comptes[o["categorie_finale"]] += 1
        lignes.append({"image": nom, **comptes})
        if progression:
            progression(k, len(images), nom)

    report = pd.DataFrame(lignes, columns=["image", *COLONNES_CIRCULATION, *COLONNES_STATIONNES])
    if fichier_report_brut:
        report = completer_report(report, fichier_report_brut).sort_values("image")
    journal = pd.DataFrame(journal)
    report.to_csv(fichier_report, index=False)
    journal.to_csv(fichier_log, index=False)
    return report, journal


def completer_report(report, fichier_report_brut):
    """Ajoute les images sans aucune détection (absentes du fichier objets)."""
    brut = pd.read_csv(fichier_report_brut)
    manquantes = brut.loc[~brut["image"].isin(report["image"]), ["image"]]
    return pd.concat([report, manquantes], ignore_index=True).fillna(0).astype(
        {c: int for c in report.columns if c != "image"})


# --- Visualisation des décisions ---------------------------------------------

COULEURS = {"compte": (40, 180, 70), "stationne": (230, 140, 20), "exclu": (220, 50, 50)}


def dessiner_decisions(chemin_image, objets):
    """Image avec les boîtes : vert = compté, orange = stationné, rouge = autre exclusion."""
    with Image.open(chemin_image) as img:
        img = img.convert("RGB")
    d = ImageDraw.Draw(img)
    epaisseur = max(2, img.width // 400)
    taille = max(14, img.width // 60)
    try:  # police avec accents (Windows), sinon police par défaut
        police = ImageFont.truetype("arial.ttf", taille)
    except OSError:
        police = ImageFont.load_default(size=taille)
    for o in objets:
        if o["decision"] == "compte":
            couleur, texte = COULEURS["compte"], o["categorie_finale"]
        elif "station" in str(o["categorie_finale"]):
            couleur, texte = COULEURS["stationne"], "garé"
        else:
            couleur, texte = COULEURS["exclu"], o["categorie_finale"]
        d.rectangle((o["x1"], o["y1"], o["x2"], o["y2"]), outline=couleur, width=epaisseur)
        d.text((o["x1"] + 4, o["y1"] + 2), texte, fill=couleur, font=police)
    return img
