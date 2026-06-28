from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from train_decision_tree_patient import CSV_PATH, TARGET_COLUMN, MODEL_PATH as TABULAR_MODEL_PATH
from train_hog_svm_images import DATASET_DIR, MODEL_PATH as IMAGE_MODEL_PATH
from predict_decision_tree_patient import predict_row as predict_tabular_row
from predict_hog_svm_image import predict as predict_image

META_MODEL_PATH = Path("modelo_meta_svm/meta_svm.joblib")
TEST_SIZE = 0.25
RANDOM_STATE = 42

# "alto" riesgo + fractura = no sano
LABEL_MAP = {
    ("fractured", "alto"): "no_sano",
    ("fractured", "medio"): "no_sano",
    ("fractured", "bajo"): "no_sano",
    ("normal", "alto"): "no_sano",
    ("normal", "medio"): "sano",
    ("normal", "bajo"): "sano",
}


def build_meta_dataset() -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(CSV_PATH)
    X_tab = df.drop(columns=[TARGET_COLUMN, "pacient_id"], errors="ignore")

    tabular_bundle = joblib.load(TABULAR_MODEL_PATH)
    tabular_pipeline = tabular_bundle["pipeline"]
    tab_classes = tabular_pipeline.classes_.tolist()

    image_bundle = joblib.load(IMAGE_MODEL_PATH)
    img_model = image_bundle["model"]
    img_classes = img_model.classes_.tolist()
    image_size = tuple(image_bundle["image_size"])

    features = []
    labels = []

    for i, row in X_tab.iterrows():
        patient_id = df.loc[i, "pacient_id"] if "pacient_id" in df.columns else i
        image_path = DATASET_DIR.parent / "test" / f"paciente_{int(patient_id)}.png"

        if not image_path.exists():
            continue

        try:
            row_df = pd.DataFrame([row])
            _, tab_proba = predict_tabular_row(row_df)
            _, img_proba = predict_image(image_path=image_path)
        except Exception as e:
            print(f"  [ADVERTENCIA] Saltando paciente {patient_id}: {e}")
            continue

        tab_vec = [tab_proba.get(c, 0.0) for c in tab_classes]
        img_vec = [img_proba.get(c, 0.0) for c in img_classes]
        features.append(tab_vec + img_vec)

        tab_class = max(tab_proba, key=lambda c: tab_proba[c])
        img_class = max(img_proba, key=lambda c: img_proba[c])
        label = LABEL_MAP.get((img_class, tab_class), "no_sano")
        labels.append(label)

    return np.array(features), np.array(labels)


def main() -> None:
    print("Construyendo dataset para meta-SVM...")
    X, y = build_meta_dataset()

    if len(X) == 0:
        raise ValueError("No se encontraron pacientes con imagen. Verificá la carpeta test/.")

    print(f"  Pacientes con datos completos: {len(X)}")
    print(f"  Distribución: {dict(zip(*np.unique(y, return_counts=True)))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    model = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("\nAccuracy:", round(accuracy_score(y_test, y_pred), 4))
    print("\nMatriz de confusión:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred))

    META_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "tab_classes": list(model.classes_), "img_classes": list(model.classes_)}, META_MODEL_PATH)
    print(f"\nMeta-SVM guardado en: {META_MODEL_PATH.resolve()}")


if __name__ == "__main__":
    main()
