import pytesseract
from PIL import Image
import re
import json
import os

# === OCR ===
def ocr_image(image_path, lang="fra"):
    text = pytesseract.image_to_string(Image.open(image_path), lang=lang)
    return text

# === Extraction par Regex ===
def extract_entities(text):
    # Nom et Prénom
    nom_prenom = re.search(
    r"atteste que M\.?/Mme\s*:\s*([A-ZÉÈÊÂÎÔÛ\-]+)\s+([A-ZÉÈÊÂÎÔÛ\-]+)", text
)
    
    # Diplôme
    diplome = re.search(r"a obtenu le\s*:\s*(.+)", text)

    # Spécialité
    specialite = re.search(r"Filière\s*:\s*(.+)", text)

    # Établissement
    etablissement = re.search(r"Etablissement\s*:\s*([A-ZÉÈÊÂÎÔÛ0-9\s\-]+(?:\n[A-ZÉÈÊÂÎÔÛ0-9\s\-]+)?)", text)

    # Année (Promotion)
    annee = re.search(r"Promotion\s*:\s*(?:[A-ZÉÈA-Za-z]+\s*)?(\d{4})", text)

    return {
        "Nom": nom_prenom.group(1) if nom_prenom else None,
        "Prénom": nom_prenom.group(2) if nom_prenom else None,
        "Diplôme": diplome.group(1).strip() if diplome else None,
        "Spécialité": specialite.group(1).strip() if specialite else None,
        "Établissement": etablissement.group(1).replace("\n", " ").strip() if etablissement else None,
        "Année": annee.group(1) if annee else None
    }

# === Pipeline complet pour une image ===
def process_diploma(image_path):
    text = ocr_image(image_path)
    return extract_entities(text)


# === Exemple d’utilisation ===
if __name__ == "__main__":
    img_path = r"C:\Projet_Diplome\processed_diplomas_train\250136434_DIPLOME.png"
    data = process_diploma(img_path)
    print(json.dumps(data, indent=4, ensure_ascii=False))
