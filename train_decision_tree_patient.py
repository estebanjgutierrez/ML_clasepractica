from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

CSV_PATH = Path("pacients.csv")
TARGET_COLUMN = "riesgo_clinico"
MODEL_PATH = Path("modelo_tabular_arbol_decision/tabular_decision_tree/modelo_arbol_pacientes.joblib")
TEST_SIZE = 0.25
RANDOM_STATE = 42


def main() -> None:
    df = pd.read_csv(CSV_PATH)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"No existe la columna objetivo '{TARGET_COLUMN}' en {CSV_PATH}")

    X = df.drop(columns=[TARGET_COLUMN, "pacient_id"], errors="ignore")
    y = pd.cut(df[TARGET_COLUMN], bins=3, labels=["bajo", "medio", "alto"]).astype(str)

    categorical_columns = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_columns = [c for c in X.columns if c not in categorical_columns]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_columns),
            ("cat", categorical_transformer, categorical_columns)
        ]
    )

    model = DecisionTreeClassifier(
        max_depth=4,
        min_samples_split=8,
        min_samples_leaf=4,
        random_state=RANDOM_STATE
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print("\nAccuracy:")
    print(round(accuracy_score(y_test, y_pred), 4))

    print("\nMatriz de confusión:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification report:")
    print(classification_report(y_test, y_pred))

    bundle = {
        "pipeline": pipeline,
        "target_column": TARGET_COLUMN,
        "feature_columns": X.columns.tolist(),
        "class_names": sorted(y.unique().tolist())
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    print(f"\nModelo guardado en: {MODEL_PATH.resolve()}")


if __name__ == "__main__":
    main()
