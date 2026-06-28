from pathlib import Path

import joblib
from skimage.color import rgb2gray
from skimage.feature import hog
from skimage.io import imread
from skimage.transform import resize

MODEL_PATH = Path("modelo_imagen_hog_svm/image_hog_svm/modelo_svm_imagenes.joblib")
IMAGE_PATH = Path("imagen_paciente.png")


def extract_hog_features(image_path: Path, image_size):
    image = imread(image_path)

    if image.ndim == 3:
        image = rgb2gray(image[:, :, :3])
    if image.ndim > 2:
        image = image[:, :, 0]

    image = resize(image, image_size, anti_aliasing=True)

    features = hog(
        image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features.reshape(1, -1)


def predict(image_path: Path = IMAGE_PATH, model_path: Path = MODEL_PATH) -> tuple[str, dict]:
    bundle = joblib.load(model_path)
    model = bundle["model"]
    image_size = tuple(bundle["image_size"])

    X = extract_hog_features(image_path, image_size)
    predicted_class = model.predict(X)[0]
    predicted_proba = model.predict_proba(X)[0]
    class_names = model.classes_.tolist()
    return str(predicted_class), dict(zip(class_names, predicted_proba))


def main() -> None:
    predicted_class, proba = predict()
    print("Clase predicha:", predicted_class)
    print("Probabilidades:")
    for cls, prob in proba.items():
        print(f"  {cls}: {prob:.4f}")


if __name__ == "__main__":
    main()
