import random
import spacy
from spacy.training.example import Example
from sklearn.model_selection import train_test_split

# ---------------------
# Labels et données
# ---------------------
LABELS = ["NOM", "PRENOM", "TYPEDIPLOME", "SPECIALITE", "ANNEEDIPLOME"]

# TRAIN_DATA doit être une liste [(texte, {"entities": [...]})]
# Exemple : 
# TRAIN_DATA = [
#     ("Jean Dupont a obtenu le Diplôme de Technicien en Informatique en 2020", 
#      {"entities": [(0, 4, "PRENOM"), (5, 11, "NOM"), (26, 55, "DIPLOME"), (59, 68, "ANNEE")]}),
# ]
TRAIN_DATA = [
    
]
# Split train / validation
train_data, val_data = train_test_split(TRAIN_DATA, test_size=0.2, random_state=42)

# ---------------------
# Création du pipeline
# ---------------------
nlp = spacy.blank("fr")   # modèle vierge français
ner = nlp.add_pipe("ner")

# Ajouter les labels
for label in LABELS:
    ner.add_label(label)

# ---------------------
# Entraînement
# ---------------------
optimizer = nlp.begin_training()

for itn in range(30):  # nombre d'itérations
    random.shuffle(train_data)
    losses = {}
    for text, annotations in train_data:
        doc = nlp.make_doc(text)
        example = Example.from_dict(doc, annotations)
        nlp.update([example], drop=0.2, losses=losses)
    print(f"Iteration {itn}, Losses: {losses}")

# ---------------------
# Évaluation sur val
# ---------------------
def evaluate(ner_model, data):
    tp, fp, fn = 0, 0, 0
    for text, ann in data:
        doc = ner_model(text)
        pred_ents = [(ent.start_char, ent.end_char, ent.label_) for ent in doc.ents]
        true_ents = ann["entities"]

        for ent in pred_ents:
            if ent in true_ents:
                tp += 1
            else:
                fp += 1

        for ent in true_ents:
            if ent not in pred_ents:
                fn += 1

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return precision, recall, f1

precision, recall, f1 = evaluate(nlp, val_data)
print(f"\n📊 Validation scores:")
print(f"  Precision: {precision:.3f}")
print(f"  Recall:    {recall:.3f}")
print(f"  F1-score:  {f1:.3f}")

# ---------------------
# Sauvegarde du modèle
# ---------------------
nlp.to_disk("ner_diplome_model_3")
print("\n✅ Modèle sauvegardé dans 'ner_diplome_model'")
