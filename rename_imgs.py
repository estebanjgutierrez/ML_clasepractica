from pathlib import Path
import os

directories = [
    "test/fractured",
    "test/normal"
]

all_images = []
for directory in directories:
    if os.path.exists(directory):
        for file in os.listdir(directory):
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                all_images.append((directory, file))
 
# Renombrar imágenes secuencialmente
counter = 1
for directory, filename in all_images:
    old_path = os.path.join(directory, filename)
    new_path = os.path.join(directory, f"paciente_{counter}.png")
    
    os.rename(old_path, new_path)
    print(f"Renombrado: {filename} -> paciente_{counter}.png")
    counter += 1
 
print(f"Total de imágenes renombradas: {counter - 1}")