import os
import pytesseract
from PIL import Image
import re
import json

# === OCR ===
def ocr_image(image_path, lang="fra"):
    text = pytesseract.image_to_string(Image.open(image_path), lang=lang)
    return text

# === Extract entities and also trim the text around them ===
def extract_entities_and_trim(text):
    nom_prenom = re.search(r"atteste que M\.?/Mme\s*:\s*([A-ZÉÈÊÂÎÔÛ\-]+)\s+([A-ZÉÈÊÂÎÔÛ\-]+)", text)
    diplome = re.search(r"a obtenu le\s*:\s*(.+?)(?:\n|Filière|$)", text, re.S)
    specialite = re.search(r"Filière\s*:\s*(.+?)(?:\n|Etablissement|$)", text, re.S)
    etablissement = re.search(r"Etablissement\s*:\s*([A-ZÉÈÊÂÎÔÛ0-9\s\-]+(?:\n[A-ZÉÈÊÂÎÔÛ0-9\s\-]+)?)", text, re.S)
    annee = re.search(r"Promotion\s*:\s*(?:[A-ZÉÈA-Za-z]+\s*)?(\d{4})", text)

    entities_dict = {
        "NOM": nom_prenom.group(1) if nom_prenom else None,
        "PRENOM": nom_prenom.group(2) if nom_prenom else None,
        "DIPLOME": diplome.group(1).replace("\n", " ").strip() if diplome else None,
        "SPECIALITE": specialite.group(1).replace("\n", " ").strip() if specialite else None,
        "ETABLISSEMENT": etablissement.group(1).replace("\n", " ").strip() if etablissement else None,
        "ANNEE": annee.group(1) if annee else None
    }

    # --- Trim text from the start of "atteste que" to the last found entity ---
    positions = []
    for val in entities_dict.values():
        if val:
            start = text.find(val)
            end = start + len(val)
            positions.append((start, end))
    if positions:
        min_start = min(start for start, end in positions)
        max_end = max(end for start, end in positions)
        trimmed_text = text[min_start:max_end]
    else:
        trimmed_text = text

    return entities_dict, trimmed_text

# === Generate SpaCy spans ===
def generate_spans(text, entities_dict):
    spans = []
    for label, value in entities_dict.items():
        if value:
            start = text.find(value)
            if start != -1:
                end = start + len(value)
                spans.append((start, end, label))
    return spans

# === Create TRAIN_DATA for all images in folder ===
def create_train_data(folder_path):
    train_data = []
    for filename in os.listdir(folder_path):
        if filename.lower().endswith((".png", ".jpg", ".jpeg")):
            image_path = os.path.join(folder_path, filename)
            text = ocr_image(image_path)
            entities, trimmed_text = extract_entities_and_trim(text)
            spans = generate_spans(trimmed_text, entities)
            if spans:
                train_data.append((trimmed_text, {"entities": spans}))
    return train_data

# === Usage ===
folder = r"C:\Projet_Diplome\resized_diplomas_train"
TRAIN_DATA = create_train_data(folder)

# Optional: save to JSON
with open("train_data_trimmed.json", "w", encoding="utf-8") as f:
    json.dump(TRAIN_DATA, f, ensure_ascii=False, indent=4)

print(f"{len(TRAIN_DATA)} examples created with trimmed text for SpaCy training.")
