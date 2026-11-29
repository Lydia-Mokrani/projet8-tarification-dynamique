import pandas as pd

df = pd.read_csv(r"C:\Users\HP\Desktop\projet8\data\amazon_reviews_period.csv")
df["label"] = (df["rating"] >= 4).astype(int)

# Même échantillon de test que test_distilbert.py
pos = df[df.label == 1].sample(1000, random_state=42)
neg = df[df.label == 0].sample(1000, random_state=42)
test = pd.concat([pos, neg]).sample(frac=1, random_state=42)

# Entraînement : produits absents du test
reste = df[~df["asin"].isin(set(test["asin"]))]
n = min(8000, (reste.label == 0).sum(), (reste.label == 1).sum())
train = pd.concat([
    reste[reste.label == 1].sample(n, random_state=42),
    reste[reste.label == 0].sample(n, random_state=42),
]).sample(frac=1, random_state=42)

train[["text", "label"]].to_csv(r"C:\Users\HP\Desktop\projet8\data\ft_train.csv", index=False)
test[["text", "label"]].to_csv(r"C:\Users\HP\Desktop\projet8\data\ft_test.csv", index=False)

print("Entraînement :", len(train), "avis (", n, "par classe )")
print("Test :", len(test), "avis")
print("Produits communs train/test :", len(set(train["asin"]) & set(test["asin"])))
