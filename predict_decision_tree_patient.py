from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path("modelo_tabular_arbol_decision/tabular_decision_tree/modelo_arbol_pacientes.joblib")
PATIENT_ROW_PATH = Path("paciente_nuevo.csv")


def predict(patient_csv: Path = PATIENT_ROW_PATH, model_path: Path = MODEL_PATH) -> tuple[str, dict]:
    bundle = joblib.load(model_path)
    pipeline = bundle["pipeline"]

    df = pd.read_csv(patient_csv)
    if len(df) != 1:
        raise ValueError("El archivo del paciente debe tener exactamente una fila")

    return predict_row(df, model_path)


def predict_row(row: pd.DataFrame, model_path: Path = MODEL_PATH) -> tuple[str, dict]:
    bundle = joblib.load(model_path)
    pipeline = bundle["pipeline"]

    predicted_class = pipeline.predict(row)[0]
    predicted_proba = pipeline.predict_proba(row)[0]
    class_names = pipeline.classes_.tolist()
    return str(predicted_class), dict(zip(class_names, predicted_proba))


def main() -> None:
    predicted_class, proba = predict()
    print("Clase predicha:", predicted_class)
    print("Probabilidades:")
    for cls, prob in proba.items():
        print(f"  {cls}: {prob:.4f}")


if __name__ == "__main__":
    main()
