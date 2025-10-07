import os
import shutil

# Dossiers
images_dir = r"C:\Projet_Diplome\train_diplomas"
labels_dir = r"C:\Projet_Diplome\dataset\train\labels"
output_dir = r"C:\Projet_Diplome\train_json"

# Crée le dossier de destination s'il n'existe pas
os.makedirs(output_dir, exist_ok=True)

# Parcours des fichiers PNG dans le dossier des images
for filename in os.listdir(images_dir):
    if filename.lower().endswith(".png"):
        base_name = os.path.splitext(filename)[0]  # nom sans extension
        json_file = f"{base_name}.json"
        json_path = os.path.join(labels_dir, json_file)
        
        # Vérifie si le fichier JSON existe
        if os.path.exists(json_path):
            shutil.copy(json_path, os.path.join(output_dir, json_file))
            print(f"Copié : {json_file}")
        else:
            print(f"Pas trouvé : {json_file}")
