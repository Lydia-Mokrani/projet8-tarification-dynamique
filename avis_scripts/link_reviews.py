import pandas as pd
import numpy as np

d = "data/"
avis = pd.read_csv(d + "amazon_reviews_period.csv")
tr = pd.read_csv(d + "ft_train.csv")
te = pd.read_csv(d + "ft_test.csv")
vus = set(tr["text"]) | set(te["text"])
avis = avis[~avis["text"].isin(vus)].copy()

prod = pd.read_csv(d + "products_categories.csv", dtype={"product_id": str})
groupes = {
    "deco": prod[prod["category"] == "deco"]["product_id"].tolist(),
    "cuisine": prod[prod["category"] == "cuisine"]["product_id"].tolist(),
    "rangement_papeterie": prod[prod["category"] == "rangement_papeterie"]["product_id"].tolist(),
    "sacs_autres": prod[prod["category"].isin(["sacs", "autres"])]["product_id"].tolist(),
}

def cible(c):
    if c == "Home Dcor":
        return "deco"
    if c == "Kitchen & Dining":
        return "cuisine"
    if c == "Storage & Organization":
        return "rangement_papeterie"
    return "sacs_autres"

avis["groupe"] = avis["amazon_category"].map(cible)
rng = np.random.default_rng(42)
avis["product_id"] = [rng.choice(groupes[g]) for g in avis["groupe"]]

sortie = avis[["product_id", "week", "text", "rating"]]
sortie.to_csv(d + "reviews_for_project.csv", index=False, encoding="utf-8")

avis["neg"] = avis["rating"] <= 2
print("Avis rattaches :", len(sortie))
print(avis.groupby("groupe")["neg"].agg(["count", "sum"]).rename(columns={"count": "avis", "sum": "negatifs"}))
print("Produits avec au moins 1 avis :", sortie["product_id"].nunique(), "sur", len(prod))
neg_par_produit = avis[avis["neg"]].groupby("product_id").size()
print("Produits avec au moins 1 negatif :", len(neg_par_produit), "sur", len(prod))
