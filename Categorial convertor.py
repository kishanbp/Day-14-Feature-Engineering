import pandas as pd
from sklearn.preprocessing import LabelEncoder
data = {
    "Transmission": ["Automatic", "Manual", "Automatic", "Manual", "Automatic",
                     "Manual", "Automatic", "Manual", "Automatic", "Manual"],
    "Color": ["Red", "Blue", "Green", "Blue", "Red",
              "Green", "Blue", "Red", "Green", "Blue"]}
df = pd.DataFrame(data)
csv_file = "car_data.csv"
df.to_csv(csv_file, index=False)
print(f"CSV '{csv_file}' generated successfully with 10 rows.\n")

df = pd.read_csv(csv_file)
print("Original Dataset:\n")
print(df)
print("\n" + "="*50)

le = LabelEncoder()
df["Transmission"] = le.fit_transform(df["Transmission"])
print("After Label Encoding (Transmission):\n")
print(df)
print("\nEncoding Mapping:")
for index, label in enumerate(le.classes_):
    print(f"{label} --> {index}")

print("\n" + "="*50)
df_encoded = pd.get_dummies(df, columns=["Color"], drop_first=True)
print("Final Encoded Dataset:\n")
print(df_encoded)
print("\nFinal Columns:", df_encoded.columns.tolist())
