import pandas as pd

df = pd.read_csv("data/hh_ru.csv", sep=";")

print("ЗП: currency suffix")
print(df["ЗП"].str.extract(r"([^\d\s]+\.?)\s*$")[0].value_counts().head(10))
print(df["ЗП"].sample(8, random_state=1).tolist())

print("\nПол, возраст")
print(df["Пол, возраст"].str.extract(r"^(\w+)")[0].value_counts())
print(
    "rows without 'NN лет/год/года':",
    (~df["Пол, возраст"].str.contains(r"\d+\s+(?:лет|год|года)")).sum(),
)

print("\n'Не указано' share per column")
print(df.apply(lambda s: s.astype(str).str.contains("Не указано").mean()).round(3))

print("\nОпыт работы length (chars)")
print(df["Опыт работы"].str.len().describe().round(0))

print("\nГород")
print(df["Город, переезд, командировки"].sample(5, random_state=2).tolist())
print("\nTop positions")
print(df["Ищет работу на должность:"].value_counts().head(10))

print("\nduplicate rows:", df.duplicated().sum())
