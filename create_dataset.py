from ucimlrepo import fetch_ucirepo
import os

heart_disease = fetch_ucirepo(id=45)

X = heart_disease.data.features
y = heart_disease.data.targets

os.makedirs("dataset", exist_ok=True)

dataset = X.copy()
dataset["num"] = y.iloc[:, 0]

dataset.to_csv("dataset/heart_disease.csv", index=False)

print("Dataset CSV created successfully!")
print("Shape:", dataset.shape)