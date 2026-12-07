
import os

folder = "data/raw"

for filename in os.listdir(folder):
    if "few_shot" in filename.lower():
        path = os.path.join(folder, filename)

        print("\nFILE:", filename)
        print("=" * 60)

        with open(path, "r", encoding="utf-8") as file:
            print(file.read())
