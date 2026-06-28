import pandas as pd
import numpy as np

# Crear listas para los datos
pacient_ids = []
diagnoses = []
probabilities = []

for i in range(1, 505):
    pacient_ids.append(i)
    diagnoses.append(np.random.choice(["normal", "fractured"]))
    probabilities.append(np.random.uniform(0, 1))

# Generar arrays de datos
edad = np.random.randint(18, 80, size=504)
sexo = np.random.choice(["M", "F"], size=504)
saturacion = np.random.randint(90, 100, size=504)
glucosa = np.random.randint(70, 140, size=504)
dolor = np.random.choice(["si", "no"], size=504)
presion_sistolica = np.random.randint(90, 140, size=504)

# Calcular riesgo_clinico vectorizado
riesgo_clinico = (edad/44) + (np.where(sexo == "M", 1, 0)) + (saturacion/95) + (glucosa/100) + (np.where(dolor == "si", 1, 0)) + (presion_sistolica/110)

# Crear DataFrame directamente
df = pd.DataFrame({
    "pacient_id": pacient_ids,
    "edad": edad,
    "sexo": sexo,
    "saturacion": saturacion,
    "glucosa": glucosa,
    "dolor": dolor,
    "presion_sistolica": presion_sistolica,
    "riesgo_clinico": riesgo_clinico
})

df.to_csv("pacients.csv", index=False)