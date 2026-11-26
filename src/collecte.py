"""
Collecte des images Mapillary autour d'un point GPS.

Reprend la logique de test_student.py (tuiles vectorielles Mapillary au
zoom 14, puis URL de chaque image via l'API Graph) sous forme de fonction
réutilisable, avec :
  - un vrai rayon en mètres (distance de Haversine) au lieu d'un carré ;
  - un fichier images.csv (id, latitude, longitude, date de prise de vue, séquence) ;
  - le jeton lu dans le fichier .env (MAPILLARY_TOKEN), jamais dans le code.

Documentation : https://www.mapillary.com/developer/api-documentation
"""

import csv
import math
import os

import mercantile
import requests
from vt2geojson.tools import vt_bytes_to_geojson

URL_TUILE = "https://tiles.mapillary.com/maps/vtp/mly1_public/2/{z}/{x}/{y}?access_token={token}"
URL_IMAGE = "https://graph.mapillary.com/{id}?fields=thumb_2048_url"
ZOOM = 14  # seul niveau de zoom où les points images sont disponibles


def lire_token():
    """Jeton Mapillary depuis la variable d'environnement ou le fichier .env."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    return os.getenv("MAPILLARY_TOKEN")


def distance_m(lat1, lon1, lat2, lon2):
    """Distance en mètres entre deux points GPS (formule de Haversine)."""
    r = 6_371_000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def lister_images(lat, lon, rayon_m=200, token=None):
    """Liste les images Mapillary situées à moins de rayon_m mètres du point."""
    token = token or lire_token()
    if not token:
        raise ValueError("Jeton Mapillary manquant (MAPILLARY_TOKEN dans le fichier .env).")

    # Rectangle englobant le cercle (1° de latitude ≈ 111 km)
    dlat = rayon_m / 111_000
    dlon = rayon_m / (111_000 * math.cos(math.radians(lat)))
    tuiles = mercantile.tiles(lon - dlon, lat - dlat, lon + dlon, lat + dlat, ZOOM)

    images = {}
    for t in tuiles:
        rep = requests.get(URL_TUILE.format(z=t.z, x=t.x, y=t.y, token=token), timeout=30)
        rep.raise_for_status()
        donnees = vt_bytes_to_geojson(rep.content, t.x, t.y, t.z, layer="image")
        for f in donnees["features"]:
            lon_i, lat_i = f["geometry"]["coordinates"][:2]
            d = distance_m(lat, lon, lat_i, lon_i)
            if d <= rayon_m:
                p = f["properties"]
                images[str(p["id"])] = {
                    "image_id": str(p["id"]),
                    "latitude": lat_i,
                    "longitude": lon_i,
                    "distance_m": round(d, 1),
                    "captured_at": p.get("captured_at", ""),  # ms depuis 1970
                    "sequence_id": p.get("sequence_id", ""),
                }
    # Les plus proches du point d'abord
    return sorted(images.values(), key=lambda i: i["distance_m"])


def telecharger_images(lat, lon, dossier, rayon_m=200, max_images=50, token=None,
                       progression=None):
    """
    Télécharge au plus max_images images autour du point dans dossier.

    progression : fonction optionnelle appelée avec (indice, total, image_id).
    Écrit dossier/images.csv et retourne la liste des métadonnées téléchargées.
    """
    token = token or lire_token()
    os.makedirs(dossier, exist_ok=True)
    candidates = lister_images(lat, lon, rayon_m, token)[:max_images]
    entete = {"Authorization": f"OAuth {token}"}

    telechargees = []
    for i, meta in enumerate(candidates, start=1):
        chemin = os.path.join(dossier, f"{meta['image_id']}.jpg")
        try:
            if not os.path.exists(chemin):  # pas de re-téléchargement
                rep = requests.get(URL_IMAGE.format(id=meta["image_id"]), headers=entete, timeout=30)
                rep.raise_for_status()
                url = rep.json().get("thumb_2048_url")
                if not url:
                    continue
                contenu = requests.get(url, timeout=60).content
                with open(chemin, "wb") as f:
                    f.write(contenu)
            telechargees.append(meta)
        except requests.RequestException as e:
            print(f"⚠️ Image {meta['image_id']} ignorée : {e}")
        if progression:
            progression(i, len(candidates), meta["image_id"])

    # Métadonnées (utiles pour la carte et pour vérifier les dates de prise de vue)
    if telechargees:
        with open(os.path.join(dossier, "images.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(telechargees[0]), delimiter=";")
            w.writeheader()
            w.writerows(telechargees)
    return telechargees
