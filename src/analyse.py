"""
Détection YOLO et statistiques, sous forme de fonctions réutilisables
(utilisées par l'interface graphique, src/interface.py).

La correspondance des classes reprend celle de src/detection.py (branche
develop). Documentation : https://docs.ultralytics.com
"""

import os

import pandas as pd

# Classes COCO détectées par YOLO -> catégories du projet
CATEGORIES = {
    "person": "pietons",
    "bicycle": "velos",
    "motorcycle": "motos",
    "car": "voitures",
    "bus": "bus",
    "truck": "camions",
}
COLONNES = list(CATEGORIES.values())
EXTENSIONS_IMAGES = (".jpg", ".jpeg", ".png")


def charger_yolo(nom="yolo11n.pt"):
    """Charge un modèle YOLO pré-entraîné sur COCO (téléchargé au premier appel)."""
    from ultralytics import YOLO
    return YOLO(nom)


def detecter_images(dossier, fichier_csv, modele, conf=0.5, dossier_annotees=None,
                    progression=None, fichier_objets=None):
    """
    Compte les objets de chaque catégorie dans les images de dossier.

    Écrit fichier_csv (image + une colonne par catégorie) et, si demandé,
    les images annotées (boîtes + classes) dans dossier_annotees.
    fichier_objets : CSV optionnel d'une ligne par objet détecté (classe,
                     confiance, boîte x1 y1 x2 y2 en pixels), utilisé par le
                     filtrage des détections (src/filtrage_detections.py).
    progression : fonction optionnelle appelée avec (indice, total, nom, comptage).
    Retourne le tableau des comptages (pandas.DataFrame).
    """
    images = sorted(f for f in os.listdir(dossier) if f.lower().endswith(EXTENSIONS_IMAGES))
    classes_utiles = [i for i, n in modele.names.items() if n in CATEGORIES]
    if dossier_annotees:
        os.makedirs(dossier_annotees, exist_ok=True)

    lignes, objets = [], []
    for k, nom in enumerate(images, start=1):
        res = modele.predict(os.path.join(dossier, nom), conf=conf,
                             classes=classes_utiles, verbose=False)[0]
        comptage = dict.fromkeys(COLONNES, 0)
        hauteur, largeur = res.orig_shape
        for c, p, (x1, y1, x2, y2) in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(),
                                          res.boxes.xyxy.tolist()):
            classe = res.names[int(c)]
            comptage[CATEGORIES[classe]] += 1
            objets.append({"image": nom, "classe": classe, "confiance": round(p, 3),
                           "x1": round(x1), "y1": round(y1), "x2": round(x2), "y2": round(y2),
                           "largeur_image": largeur, "hauteur_image": hauteur})
        lignes.append({"image": nom, **comptage})
        if dossier_annotees:
            res.save(filename=os.path.join(dossier_annotees, nom))
        if progression:
            progression(k, len(images), nom, comptage)

    df = pd.DataFrame(lignes, columns=["image", *COLONNES])
    os.makedirs(os.path.dirname(os.path.abspath(fichier_csv)), exist_ok=True)
    df.to_csv(fichier_csv, index=False)
    if fichier_objets:
        pd.DataFrame(objets, columns=["image", "classe", "confiance", "x1", "y1", "x2", "y2",
                                      "largeur_image", "hauteur_image"]
                     ).to_csv(fichier_objets, index=False)
    return df


def statistiques(df):
    """
    Résumé par catégorie à partir du tableau des comptages :
      - total        : nombre d'objets détectés ;
      - part_%       : part de la catégorie parmi tous les objets (répartition modale) ;
      - moyenne      : nombre moyen par image ;
      - images_avec_%: pourcentage d'images contenant au moins un objet.
    """
    cols = [c for c in COLONNES if c in df.columns]
    total = df[cols].sum()
    resume = pd.DataFrame({
        "total": total,
        "part_%": (100 * total / total.sum()).round(1) if total.sum() else 0.0,
        "moyenne": df[cols].mean().round(2),
        "images_avec_%": (100 * (df[cols] > 0).mean()).round(1),
    })
    resume.index.name = "categorie"
    return resume
