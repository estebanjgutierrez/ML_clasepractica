from pathlib import Path

import joblib
import numpy as np
from skimage.color import rgb2gray
from skimage.feature import hog
from skimage.io import imread
from skimage.transform import resize
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

DATASET_DIR = Path("train")
MODEL_PATH = Path("modelo_imagen_hog_svm/image_hog_svm/modelo_svm_imagenes.joblib")
IMAGE_SIZE = (128, 128)
TEST_SIZE = 0.25
RANDOM_STATE = 42


def load_image_features(dataset_dir: Path):
    X = []
    y = []

    class_dirs = sorted([p for p in dataset_dir.iterdir() if p.is_dir()])
    if not class_dirs:
        raise ValueError(f"No se encontraron carpetas de clases en {dataset_dir}")

    for class_dir in class_dirs:
        class_name = class_dir.name
        for img_path in sorted(class_dir.glob("*")):
            if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
                continue

            try:
                image = imread(img_path)
                if image.ndim == 3:
                    image = rgb2gray(image[:, :, :3])
                if image.ndim > 2:
                    image = image[:, :, 0]

                image = resize(image, IMAGE_SIZE, anti_aliasing=True)

                features = hog(
                    image,
                    orientations=9,
                    pixels_per_cell=(8, 8),
                    cells_per_block=(2, 2),
                    block_norm="L2-Hys"
                )

                X.append(features)
                y.append(class_name)
            except Exception as e:
                print(f"  [ADVERTENCIA] Saltando {img_path.name}: {e}")

    if not X:
        raise ValueError(f"No se encontraron imágenes válidas en {dataset_dir}")

    return np.array(X), np.array(y)


def main() -> None:
    X, y = load_image_features(DATASET_DIR)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    model = SVC(
        kernel="rbf",
        C=3.0,
        gamma="scale",
        probability=True,
        random_state=RANDOM_STATE
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("\nAccuracy:")
    print(round(accuracy_score(y_test, y_pred), 4))

    print("\nMatriz de confusión:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification report:")
    print(classification_report(y_test, y_pred))

    bundle = {
        "model": model,
        "image_size": IMAGE_SIZE,
        "class_names": sorted(np.unique(y).tolist())
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    print(f"\nModelo guardado en: {MODEL_PATH.resolve()}")


if __name__ == "__main__":
    main()
