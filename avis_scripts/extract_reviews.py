import json, re, csv, datetime

rev_path = r"C:\Users\HP\Desktop\projet8\data\Home_and_Kitchen_5.json\Home_and_Kitchen_5.json"
meta_path = r"C:\Users\HP\Desktop\projet8\data\meta_Home_and_Kitchen.json\meta_Home_and_Kitchen.json"
out_path = r"C:\Users\HP\Desktop\projet8\data\amazon_reviews_period.csv"

DEBUT = datetime.date(2010, 12, 6)
FIN = datetime.date(2011, 12, 4)           # dimanche, fin de la semaine 50
FERM_DEBUT = datetime.date(2010, 12, 27)   # semaine de fermeture
FERM_FIN = datetime.date(2011, 1, 2)
REPRISE = datetime.date(2011, 1, 3)

def semaine(d):
    if d < DEBUT or d > FIN or FERM_DEBUT <= d <= FERM_FIN:
        return None
    lundi = d - datetime.timedelta(days=d.weekday())
    w = (lundi - DEBUT).days // 7
    if d >= REPRISE:
        w -= 1
    return w

# Partie 1 : avis de la période
avis = []
n = 0
with open(rev_path, "r", encoding="utf-8") as f:
    for line in f:
        n += 1
        if n % 1000000 == 0:
            print("avis lus :", n, flush=True)
        r = json.loads(line)
        t = r.get("unixReviewTime")
        if t is None or r["overall"] == 3:
            continue
        d = datetime.datetime.fromtimestamp(t, datetime.timezone.utc).date()
        w = semaine(d)
        if w is None:
            continue
        texte = (r.get("reviewText") or "").replace("\n", " ").replace("\r", " ").strip()
        if not texte:
            continue
        avis.append((r["asin"], w, texte, int(r["overall"])))

print("Avis gardés (avant catégorie) :", len(avis), flush=True)
asins = set(a[0] for a in avis)

# Partie 2 : catégorie des produits concernés
pat = re.compile(r'"asin":\s*"([^"]+)"')
cat = {}
m = 0
with open(meta_path, "r", encoding="utf-8") as f:
    for line in f:
        m += 1
        if m % 500000 == 0:
            print("métadonnées lues :", m, flush=True)
        mo = pat.search(line)
        if not mo or mo.group(1) not in asins:
            continue
        c = json.loads(line).get("category") or []
        cat[mo.group(1)] = c[1] if len(c) > 1 else ""

# Écriture du fichier
ecrits = 0
with open(out_path, "w", encoding="utf-8", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["asin", "amazon_category", "week", "text", "rating"])
    for asin, w, texte, note in avis:
        if asin not in cat:
            continue
        wr.writerow([asin, cat[asin], w, texte, note])
        ecrits += 1

print("Lignes écrites :", ecrits)
print("Fichier :", out_path)
