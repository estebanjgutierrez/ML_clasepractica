from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from train_decision_tree_patient import main as train_tabular, MODEL_PATH as TABULAR_MODEL_PATH, CSV_PATH, TARGET_COLUMN
from train_hog_svm_images import main as train_image, MODEL_PATH as IMAGE_MODEL_PATH
from train_meta_svm import main as train_meta, META_MODEL_PATH
from predict_decision_tree_patient import predict_row as predict_tabular_row
from predict_hog_svm_image import predict as predict_image

IMAGES_DIR = Path("test")


def train_if_needed() -> None:
    if not TABULAR_MODEL_PATH.exists():
        print("Entrenando modelo tabular...")
        train_tabular()
    else:
        print("Modelo tabular ya entrenado, saltando.")

    if not IMAGE_MODEL_PATH.exists():
        print("Entrenando modelo de imágenes...")
        train_image()
    else:
        print("Modelo de imágenes ya entrenado, saltando.")

    if not META_MODEL_PATH.exists():
        print("Entrenando meta-SVM...")
        train_meta()
    else:
        print("Meta-SVM ya entrenado, saltando.")


def predict_final(tab_proba: dict, img_proba: dict, meta_bundle: dict) -> tuple[str, dict]:
    tab_classes = sorted(tab_proba.keys())
    img_classes = sorted(img_proba.keys())
    tab_vec = [tab_proba.get(c, 0.0) for c in tab_classes]
    img_vec = [img_proba.get(c, 0.0) for c in img_classes]
    X = np.array([tab_vec + img_vec])

    model = meta_bundle["model"]
    final_class = model.predict(X)[0]
    final_proba = dict(zip(model.classes_, model.predict_proba(X)[0]))
    return final_class, final_proba


def main() -> None:
    train_if_needed()

    meta_bundle = joblib.load(META_MODEL_PATH)

    df = pd.read_csv(CSV_PATH)
    X = df.drop(columns=[TARGET_COLUMN], errors="ignore")

    for i, row in X.iterrows():
        patient_id = row["pacient_id"] if "pacient_id" in row.index else i
        image_path = IMAGES_DIR / f"paciente_{int(patient_id)}.png"

        print(f"\n{'='*50}")
        print(f"Paciente #{patient_id}")

        if not image_path.exists():
            print(f"  [ADVERTENCIA] No se encontró imagen: {image_path}. Saltando.")
            continue

        row_df = pd.DataFrame([row.drop("pacient_id", errors="ignore")])

        print("1. Modelo tabular (DT)")
        tab_class, tab_proba = predict_tabular_row(row_df)
        print(f"  Clase predicha: {tab_class}")
        for cls, prob in sorted(tab_proba.items()):
            print(f"    {cls}: {prob:.4f}")

        print("2. Modelo de imágenes (HOG y esas cosas)")
        img_class, img_proba = predict_image(image_path=image_path)
        print(f"  Clase predicha: {img_class}")
        for cls, prob in sorted(img_proba.items()):
            print(f"    {cls}: {prob:.4f}")

        print("=== Decisión final (meta-SVM) ===")
        final_class, final_proba = predict_final(tab_proba, img_proba, meta_bundle)
        print(f"  Diagnóstico: {final_class}")
        for cls, prob in sorted(final_proba.items()):
            print(f"    {cls}: {prob:.4f}")


if __name__ == "__main__":
    main()
