import os
import json
import pytesseract
from PIL import Image
import re
import unicodedata
from rapidfuzz import process, fuzz
Image.MAX_IMAGE_PIXELS = None  # Désactive la limite de sécurité

OCR_LANG = "fra"
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\\tesseract.exe"

# ---------- Normalisation ----------
def normalize(s: str) -> str:
    s = s.upper()
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = s.replace("'", " ").replace("-", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s

# ---------- OCR Cleaning ----------
def remove_noise(text):
    text = re.sub(r"[^A-Z0-9\s,.:/-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def correct_ocr_errors(text):
    corrections = {
        "|": "I",
        "§": "S",
    }
    for k, v in corrections.items():
        text = text.replace(k, v)
    return text

def clean_ocr_text(text):
    text = normalize(text)
    text = remove_noise(text)
    text = correct_ocr_errors(text)
    return text

# ---------- Fuzzy Matching ----------
def find_best_match(value: str, text: str, threshold: int = 80):
    if not value:
        return None

    norm_value = normalize(value)
    norm_text = normalize(text)
    tokens = norm_text.split()
    candidates = []

    target_len = len(norm_value.split())
    for i in range(len(tokens) - target_len + 1):
        window = " ".join(tokens[i:i+target_len])
        candidates.append((window, i))

    if not candidates:
        return None

    best, score, _ = process.extractOne(
        norm_value, [c[0] for c in candidates], scorer=fuzz.ratio
    )

    if score >= threshold:
        start = norm_text.find(best)
        if start != -1:
            return (start, start + len(best))
    return None

# ---------- Overlap Removal ----------
def remove_overlaps(entities):
    entities = sorted(entities, key=lambda x: (x[0], x[1]))  # tri par position
    clean = []
    last_end = -1
    for start, end, label in entities:
        if start >= last_end:  # pas de chevauchement
            clean.append((start, end, label))
            last_end = end
        else:
            print(f"[WARN] Overlap removed: {(start, end, label)}")
    return clean

# ---------- Processing ----------
def process_image(image_path, prep_image_path, meta):
    # OCR original
    img_orig = Image.open(image_path)
    ocr_text_orig = pytesseract.image_to_string(img_orig, lang=OCR_LANG)
    ocr_text_orig = clean_ocr_text(ocr_text_orig)

    # OCR prétraitée
    img_prep = Image.open(prep_image_path)
    ocr_text_prep = pytesseract.image_to_string(img_prep, lang=OCR_LANG)
    ocr_text_prep = clean_ocr_text(ocr_text_prep)

    # Fusion → concaténer et enlever doublons
    combined_text = (ocr_text_orig + " " + ocr_text_prep).strip()
    combined_text = re.sub(r"\s+", " ", combined_text)

    entities = []
    if "gt_parse" in meta:
        for label, value in meta["gt_parse"].items():
            if not value:
                continue
            span = find_best_match(str(value), combined_text)
            if span:
                entities.append((span[0], span[1], label.upper()))
            else:
                print(f"[WARN] No match for '{value}' in {image_path}")

    # Supprimer les chevauchements
    entities = remove_overlaps(entities)

    return (combined_text, {"entities": entities})

# Dossiers
IMAGES_DIR_ORIG = r"C:\Projet_Diplome\diplome_training_1"
IMAGES_DIR_PREP = r"C:\Projet_Diplome\diplome_training_2"
ANNOT_DIR = r"C:\Projet_Diplome\json_training"
OUTPUT_FILE = r"C:\Projet_Diplome\train_data.json"

os.makedirs(IMAGES_DIR_ORIG, exist_ok=True)
os.makedirs(IMAGES_DIR_PREP, exist_ok=True)
os.makedirs(ANNOT_DIR, exist_ok=True)

# ---------- Main ----------
def main():
    TRAIN_DATA = []

    for json_file in os.listdir(ANNOT_DIR):
        if not json_file.endswith(".json"):
            continue

        json_path = os.path.join(ANNOT_DIR, json_file)
        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        image_file = json_file.replace(".json", ".png")
        image_path_orig = os.path.join(IMAGES_DIR_ORIG, image_file)
        image_path_prep = os.path.join(IMAGES_DIR_PREP, image_file)

        if not os.path.exists(image_path_orig):
            print(f"[WARN] Image originale manquante : {image_file}")
            continue
        if not os.path.exists(image_path_prep):
            print(f"[WARN] Image prétraitée manquante : {image_file}")
            continue

        text, ent_dict = process_image(image_path_orig, image_path_prep, meta)
        TRAIN_DATA.append((text, ent_dict))

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(TRAIN_DATA, f, ensure_ascii=False, indent=4)

    print(f"✅ All training data saved in {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
