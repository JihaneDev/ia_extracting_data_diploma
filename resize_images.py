import os
from PIL import Image
Image.MAX_IMAGE_PIXELS = None  # Désactive la limite de sécurité

TARGET_SIZE = (1024, 1024)  # Taille cible
FORMAT = "PNG"  # Format PNG pour une qualité sans perte

def resize_and_pad(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    for file in os.listdir(input_dir):
        if file.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff")):
            input_path = os.path.join(input_dir, file)
            # Garde l'extension originale ou force .png selon votre besoin
            output_path = os.path.join(output_dir, os.path.splitext(file)[0] + ".png")

            try:
                img = Image.open(input_path).convert("RGB")
                
                # Étape 1: Redimensionnement intelligent (conserve le ratio)
                img.thumbnail((TARGET_SIZE[0], TARGET_SIZE[1]), Image.Resampling.LANCZOS)
                
                # Étape 2: Création d'une image carrée avec padding noir
                new_img = Image.new("RGB", TARGET_SIZE, (0, 0, 0))
                new_img.paste(img, ((TARGET_SIZE[0] - img.width) // 2, (TARGET_SIZE[1] - img.height) // 2))
                
                # Sauvegarde en PNG (sans paramètre de qualité car inutile pour PNG)
                new_img.save(output_path, FORMAT)
                print(f"[SUCCÈS] {file} → {TARGET_SIZE[0]}x{TARGET_SIZE[1]} (PNG)")

            except Exception as e:
                print(f"[ERREUR] {file}: {str(e)}")

if __name__ == "__main__":
    resize_and_pad("processed_diplomas_train", "resized_diplomas_train")
    resize_and_pad("processed_diplomas_val", "resized_diplomas_val")