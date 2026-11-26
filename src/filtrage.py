"""
Filtrage des images Mapillary avant la détection YOLO.

Objectif (sujet, section 4 et annexe B) : ne conserver que les images prises
depuis la voie de circulation, et écarter les parkings (véhicules stationnés),
les vues d'intérieur et les vues non exploitables (aériennes, trop éloignées).

Deux modèles vision-langage sont possibles :
  - BLIP-2 (Salesforce/blip2-opt-2.7b) : on lui pose une question oui/non.
    Recommandé par le sujet, mais lourd (~15 Go en float32) : utilisé par
    défaut seulement si un GPU est disponible.
  - CLIP (openai/clip-vit-base-patch32) : classification « zero-shot » de
    l'image parmi plusieurs descriptions textuelles. Léger, utilisé sur CPU.

Règles de décision (à expliciter dans la présentation) :
  - BLIP-2 : image conservée si la réponse générée commence par « yes ».
  - CLIP   : image conservée si la description « scène de circulation » est la
             plus probable ET que sa probabilité dépasse SEUIL_CLIP.

Chaque décision est enregistrée dans un CSV (image, décision, score/réponse)
pour pouvoir vérifier le filtrage sur un échantillon, comme le demande le sujet.

Utilisation autonome (pour les tests) :
    python src/filtrage.py DOSSIER_IMAGES [-s DOSSIER_SORTIE] [-m auto|clip|blip2]

Références à citer :
  - https://huggingface.co/Salesforce/blip2-opt-2.7b
  - https://huggingface.co/openai/clip-vit-base-patch32
  - https://huggingface.co/docs/transformers
"""

import argparse
import csv
import os
import shutil

import torch
from PIL import Image

EXTENSIONS_IMAGES = (".png", ".jpg", ".jpeg")

# --- Paramètres BLIP-2 -------------------------------------------------------
NOM_BLIP2 = "Salesforce/blip2-opt-2.7b"
# Question reprise mot pour mot du sujet (annexe B).
QUESTION_BLIP2 = (
    "Question: Is this a street scene viewed from a road? "
    "Answer yes or no."
)

# --- Paramètres CLIP ---------------------------------------------------------
NOM_CLIP = "openai/clip-vit-base-patch32"
# Le sujet ne fournit pas de libellés pour CLIP : ils traduisent ses critères.
# Le premier est la classe « à conserver » (reprend la question BLIP-2), les
# autres décrivent les cas à écarter cités dans le sujet.
# Attention : CLIP comprend mal les négations (« a photo that does not show a
# road » est rapproché des photos de route) : chaque cas à rejeter est donc
# décrit positivement.
LIBELLES_CLIP = [
    "a photo of a street scene viewed from a road with traffic",   # à garder (fig. 3)
    "a photo of a parking lot with parked cars",                   # parking (fig. 2)
    "a photo of the interior of a car or of a building",           # intérieur
    "an aerial view or a distant landscape",                       # trop éloignée
    "a close-up photo of an object, a person or a wall",           # pas une scène de circulation
]
NOMS_COURTS_CLIP = ["route", "parking", "interieur", "eloignee", "hors_circulation"]
SEUIL_CLIP = 0.45


class FiltreImages:
    """Charge un VLM une seule fois et décide si une image est exploitable."""

    def __init__(self, modele="auto", seuil=SEUIL_CLIP):
        self.seuil = seuil  # seuil de probabilité « route » (CLIP uniquement)
        # Choix du matériel
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

        # Choix du modèle : BLIP-2 si GPU, sinon CLIP (sauf choix explicite)
        if modele == "auto":
            modele = "clip" if self.device == "cpu" else "blip2"
        if modele not in ("clip", "blip2"):
            raise ValueError(f"Modèle inconnu : {modele} (attendu : auto, clip, blip2)")
        self.modele = modele

        # float16 uniquement sur GPU (le CPU ne le gère pas bien)
        self.dtype = torch.float32 if self.device == "cpu" else torch.float16

        print(f"⚙️ Appareil : {self.device.upper()} | Modèle : {self.modele.upper()}")
        if self.modele == "blip2":
            self._charger_blip2()
        else:
            self._charger_clip()
        self.model.eval()

    def _charger_blip2(self):
        from transformers import Blip2ForConditionalGeneration, Blip2Processor

        print(f"Chargement de BLIP-2 ({NOM_BLIP2})...")
        if self.device == "cpu":
            print("⚠️ BLIP-2 sur CPU : très lent et ~15 Go de RAM nécessaires.")
        self.processor = Blip2Processor.from_pretrained(NOM_BLIP2)
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            NOM_BLIP2, torch_dtype=self.dtype, low_cpu_mem_usage=True
        ).to(self.device)

    def _charger_clip(self):
        from transformers import CLIPModel, CLIPProcessor

        print(f"Chargement de CLIP ({NOM_CLIP})...")
        self.processor = CLIPProcessor.from_pretrained(NOM_CLIP)
        self.model = CLIPModel.from_pretrained(NOM_CLIP).to(self.device)

    def evaluer(self, image):
        """Retourne (est_valide, detail) pour une image PIL en RGB."""
        if self.modele == "blip2":
            return self._evaluer_blip2(image)
        return self._evaluer_clip(image)

    def _evaluer_blip2(self, image):
        inputs = self.processor(images=image, text=QUESTION_BLIP2, return_tensors="pt")
        inputs = inputs.to(self.device, self.dtype)  # seuls les tenseurs flottants changent de type
        with torch.no_grad():
            sortie = self.model.generate(**inputs, max_new_tokens=5)
        sortie = sortie.cpu()
        inputs = {k: v.cpu() for k, v in inputs.items()}
        # Selon la version de transformers, la sortie de generate() commence ou
        # non par les jetons de la question. On ne décode que les jetons
        # générés : sinon le « yes » de « Answer yes or no » ferait accepter
        # toutes les images.
        entree = inputs["input_ids"][0]
        sortie = sortie[0]
        if len(sortie) > len(entree) and torch.equal(sortie[: len(entree)], entree):
            sortie = sortie[len(entree):]
        reponse = self.processor.decode(sortie, skip_special_tokens=True).strip().lower()
        # Règle de décision : la réponse doit commencer par « yes »
        est_valide = reponse.startswith("yes")
        return est_valide, f"reponse='{reponse}'"

    def _evaluer_clip(self, image):
        inputs = self.processor(
            text=LIBELLES_CLIP, images=image, return_tensors="pt", padding=True
        ).to(self.device)
        with torch.no_grad():
            sortie = self.model(**inputs)
        probas = sortie.logits_per_image.softmax(dim=1)[0].tolist()
        p_route = probas[0]
        # Conservée si « route » est la classe la plus probable et assez sûre
        est_valide = p_route == max(probas) and p_route > self.seuil
        detail = " ".join(f"{n}={p:.0%}" for n, p in zip(NOMS_COURTS_CLIP, probas))
        return est_valide, detail


def filtrer_images(dossier_entree, dossier_sortie, filtre=None, fichier_log=None,
                   progression=None):
    """
    Copie dans dossier_sortie les images de dossier_entree jugées exploitables.

    filtre      : instance de FiltreImages (créée si None, modèle « auto »).
    fichier_log : CSV des décisions (par défaut dossier_sortie/filtrage_log.csv).
    progression : fonction optionnelle appelée après chaque image avec
                  (indice, total, nom, decision, detail) — utilisée par l'interface.
    Retourne la liste des chemins des images conservées.
    """
    if not os.path.isdir(dossier_entree):
        raise FileNotFoundError(f"Dossier introuvable : {dossier_entree}")
    os.makedirs(dossier_sortie, exist_ok=True)
    if filtre is None:
        filtre = FiltreImages()
    if fichier_log is None:
        fichier_log = os.path.join(dossier_sortie, "filtrage_log.csv")

    fichiers = sorted(
        f for f in os.listdir(dossier_entree) if f.lower().endswith(EXTENSIONS_IMAGES)
    )
    images_valides = []
    lignes_log = []

    for i, nom in enumerate(fichiers, start=1):
        chemin = os.path.join(dossier_entree, nom)
        try:
            with Image.open(chemin) as img:
                image = img.convert("RGB")
            est_valide, detail = filtre.evaluer(image)
        except Exception as e:  # image corrompue, erreur du modèle...
            print(f"⚠️ {nom} : erreur ({e})")
            lignes_log.append([nom, "erreur", str(e)])
            if progression:
                progression(i, len(fichiers), nom, "erreur", str(e))
            continue

        if est_valide:
            destination = os.path.join(dossier_sortie, nom)
            shutil.copy2(chemin, destination)
            images_valides.append(destination)
            print(f"✅ {nom} : conservée ({detail})")
        else:
            print(f"❌ {nom} : rejetée ({detail})")
        decision = "conservee" if est_valide else "rejetee"
        lignes_log.append([nom, decision, detail])
        if progression:
            progression(i, len(fichiers), nom, decision, detail)

    # Journal des décisions, pour vérifier le filtrage à la main
    with open(fichier_log, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["image", "decision", f"detail_{filtre.modele}"])
        writer.writerows(lignes_log)

    print(
        f"\nFiltrage terminé : {len(images_valides)}/{len(fichiers)} images conservées."
        f"\nJournal des décisions : {fichier_log}"
    )
    return images_valides


def main():
    parser = argparse.ArgumentParser(
        description="Filtre les images pour ne garder que les scènes de circulation."
    )
    parser.add_argument("dossier", help="dossier contenant les images à filtrer")
    parser.add_argument(
        "-s", "--sortie", default=None,
        help="dossier des images conservées (défaut : <dossier>_valides)",
    )
    parser.add_argument(
        "-m", "--modele", choices=["auto", "clip", "blip2"], default="auto",
        help="modèle de filtrage (défaut : auto = BLIP-2 si GPU, sinon CLIP)",
    )
    args = parser.parse_args()

    dossier = os.path.normpath(args.dossier)
    sortie = args.sortie or dossier + "_valides"
    filtrer_images(dossier, sortie, FiltreImages(args.modele))


if __name__ == "__main__":
    main()
