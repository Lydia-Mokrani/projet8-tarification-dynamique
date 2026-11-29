"""Adaptateur de données réelles pour le jeu Kaggle Online Retail (`data/data.csv`).

Hypothèses et limites méthodologiques (à documenter dans tout rapport) :
1. Biais de sélection (survivorship / density bias) : seuls les produits vendus dans
   chaque semaine retenue (y compris les semaines de test >= t0) sont conservés, afin de
   garantir des séries complètes sans zéros ni valeurs manquantes pour la régression log-log,
   la segmentation et le calcul du MAPE.
2. Filtrage géographique et transactionnel : uniquement `Country == "United Kingdom"`,
   hors annulations (`InvoiceNo` ne commençant pas par `"C"`), avec `Quantity > 0`,
   `UnitPrice > 0`, et exclusion des codes non-produits sans chiffre (ex. `DOT`, `M`, `POST`).
3. Semaines calendaires partielles et fermeture hivernale : la première et la dernière
   semaines calendaires (incomplètes) ainsi que toute semaine sans aucune vente (fermeture
   de fin d'année `2010-12-27/2011-01-02`) sont supprimées, puis les semaines restantes sont
   renumérotées consécutivement `0 .. T-1`. Cela introduit un décalage d'une semaine sur
   la continuité des retards (semaine 2 -> semaine 3) et sur la phase de `harmonics(w)`.
4. Une seule année d'historique (`T = 51` semaines retenues) : un seul pic saisonnier annuel
   est observé dans les données.
5. Prix hebdomadaire pondéré : calculé par produit et par semaine comme `revenue / units`
   (`sum(Quantity * UnitPrice) / sum(Quantity)`), et non comme une moyenne simple.
6. Prix catalogue et coût proxy : `p_ref` est la médiane des prix hebdomadaires observés
   strictement sur la période d'apprentissage `[:t0]` (sans fuite du futur), et `cost` est
   approché par `0.60 * p_ref` (coûts unitaires absents du jeu Kaggle).
7. Catégories par mots-clés : dérivées uniquement de `Description` (et jamais du niveau de prix).
8. Prix concurrent proxy (`comp_price`) : estimé par la médiane hebdomadaire des prix des
   AUTRES produits de la même catégorie (produit courant exclu), faute d'observations
   concurrentielles externes dans `data/data.csv`.
9. Avis clients fictifs (placeholder) : `data/data.csv` ne contient aucun avis textuel ;
   `_build_placeholder_reviews` génère un tableau minimal équilibré et neutre uniquement pour
   satisfaire l'interface de `ReputationAgent`. Aucun score de réputation ne doit être
   interprété ou présenté comme un résultat réel.
10. `simulatable=False` : aucun backtest contrefactuel (`backtest`, `reputation_quality`,
    `elasticity_quality`) n'est valide sur ces données réelles.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .data import World, world_from_tables

CATEGORY_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("sacs", ("BAG", "SHOPPER", "PURSE", "PARASOL", "UMBRELLA", "RUCKSACK", "BACKPACK")),
    (
        "cuisine",
        (
            "CAKE", "BOWL", "MUG", "CUP", "TEA", "PLATE", "NAPKIN", "OVEN", "JAR",
            "SPOON", "FORK", "BOTTLE", "FLASK", "COASTER", "TRAY", "APRON", "TOWEL",
            "GLASS", "JUG", "KITCHEN", "COOKIE", "BISCUIT", "MILK",
        ),
    ),
    (
        "deco",
        (
            "HEART", "T-LIGHT", "CANDLE", "HOLDER", "LANTERN", "SIGN", "DOORMAT",
            "CLOCK", "FRAME", "MIRROR", "CUSHION", "HANGING", "DECORATION",
            "BUNTING", "GARLAND", "VASE", "WREATH", "KNOB", "HOOK", "DRAWER",
            "LIGHT", "LAMP",
        ),
    ),
    (
        "rangement_papeterie",
        (
            "BOX", "TIN", "CASE", "CASES", "WRAP", "CARD", "TAPE", "PAPER",
            "NOTEBOOK", "STICKER", "PENCIL", "PEN", "ENVELOPE", "RIBBON", "TAG",
            "ALBUM", "DIARY", "CALENDAR", "MAGNET", "CHALKBOARD",
        ),
    ),
]


def categorize_description(description: str) -> str:
    """Assigne une catégorie produit à partir des mots-clés de `Description` (jamais du prix)."""
    text = str(description).upper()
    for category, keywords in CATEGORY_RULES:
        if any(kw in text for kw in keywords):
            return category
    return "autres"


def _build_placeholder_reviews(product_ids: list[str]) -> pd.DataFrame:
    """Construit une table d'avis placeholder neutre et équilibrée (week=0 < t0).

    Contient exactement 2 avis factices par produit à la semaine 0 :
    - 1 avis positif (rating=5, text="placeholder neutral positive review item")
    - 1 avis négatif (rating=1, text="placeholder neutral negative review item")
    Objectif uniquement technique : permettre à ReputationAgent.fit() de tourner sans signal biaisé.
    """
    rows = []
    for pid in product_ids:
        rows.append({"product_id": pid, "week": 0, "text": "placeholder neutral positive review item", "rating": 5})
        rows.append({"product_id": pid, "week": 0, "text": "placeholder neutral negative review item", "rating": 1})
    return pd.DataFrame(rows)


def _leave_one_out_category_median(weekly: pd.DataFrame, products: pd.DataFrame, n_weeks: int) -> pd.DataFrame:
    """Calcule `comp_price` comme la médiane hebdomadaire des AUTRES produits de la même catégorie."""
    piv = weekly.pivot(index="product_id", columns="week", values="price").reindex(
        index=products["product_id"], columns=range(n_weeks)
    )
    price_mat = piv.to_numpy(dtype=float)
    cats = products["category"].to_numpy()
    comp_mat = np.empty_like(price_mat)

    for cat in np.unique(cats):
        idx = np.where(cats == cat)[0]
        sub = price_mat[idx]
        if len(idx) > 1:
            for pos, row_idx in enumerate(idx):
                comp_mat[row_idx] = np.median(np.delete(sub, pos, axis=0), axis=0)
        else:
            # Repli uniquement si une catégorie synthétique ne contient qu'un seul produit
            for row_idx in idx:
                others = np.delete(price_mat, row_idx, axis=0)
                comp_mat[row_idx] = np.median(others, axis=0) if len(others) else price_mat[row_idx]

    comp_df = (
        pd.DataFrame(comp_mat, index=products["product_id"], columns=range(n_weeks))
        .stack()
        .rename("comp_price")
        .reset_index()
    )
    comp_df.columns = ["product_id", "week", "comp_price"]
    return weekly.merge(comp_df, on=["product_id", "week"], how="left")


def _load_reviews_csv(reviews_path: str | Path, dense_skus: list[str], n_weeks: int) -> tuple[pd.DataFrame, int, int]:
    """Lit un CSV d'avis avec product_id=StockCode (str), filtre aux dense_skus et semaines valides."""
    rev = pd.read_csv(reviews_path, dtype={"product_id": str})
    required = {"product_id", "week", "text", "rating"}
    missing = required - set(rev.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans reviews_path : {sorted(missing)}")
    total_rows = len(rev)
    rev = rev[["product_id", "week", "text", "rating"]].copy()
    rev["product_id"] = rev["product_id"].fillna("").astype(str).str.strip()
    rev["week"] = pd.to_numeric(rev["week"], errors="coerce")
    rev["rating"] = pd.to_numeric(rev["rating"], errors="coerce")
    dense_set = set(dense_skus)
    valid = (
        rev["product_id"].isin(dense_set)
        & rev["week"].notna()
        & (rev["week"] >= 0)
        & (rev["week"] < n_weeks)
        & rev["text"].notna()
        & rev["rating"].notna()
    )
    kept = rev.loc[valid, ["product_id", "week", "text", "rating"]].copy()
    kept["week"] = kept["week"].astype(int)
    kept["text"] = kept["text"].astype(str)
    kept = kept.reset_index(drop=True)
    dropped = total_rows - len(kept)
    print(f"[reviews] kept {len(kept)}/{total_rows} rows (dropped {dropped})")
    return kept, total_rows, dropped


def load_online_retail_tables(
    csv_path: str | Path = "data/data.csv",
    test_weeks: int = 8,
    country: str = "United Kingdom",
    cost_ratio: float = 0.60,
    reviews_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Prépare `(products, weekly, reviews, meta)` depuis le CSV Kaggle Online Retail."""
    df = pd.read_csv(
        csv_path,
        encoding="ISO-8859-1",
        usecols=["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "Country"],
    )
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["cal_week"] = df["InvoiceDate"].dt.to_period("W-SUN")
    all_weeks = pd.period_range(df["cal_week"].min(), df["cal_week"].max(), freq="W-SUN")
    if len(all_weeks) < 3:
        raise ValueError("Historique insuffisant après suppression des semaines partielles.")

    is_cancel = df["InvoiceNo"].astype(str).str.startswith("C")
    clean = df[
        (df["Country"] == country)
        & (~is_cancel)
        & (df["Quantity"] > 0)
        & (df["UnitPrice"] > 0)
    ].copy()
    clean["StockCode"] = clean["StockCode"].astype(str).str.strip()
    clean["revenue"] = clean["Quantity"] * clean["UnitPrice"]

    # Suppression des première et dernière semaines calendaires partielles + semaines sans aucune vente
    tx_per_week = clean.groupby("cal_week").size().reindex(all_weeks, fill_value=0)
    interior_weeks = list(all_weeks[1:-1])
    zero_sales_weeks = [str(w) for w in interior_weeks if tx_per_week[w] == 0]
    kept_weeks = [w for w in interior_weeks if tx_per_week[w] > 0]
    n_weeks = len(kept_weeks)
    if n_weeks <= test_weeks:
        raise ValueError(f"Nombre de semaines retenues ({n_weeks}) <= test_weeks ({test_weeks}).")

    clean_kept = clean[clean["cal_week"].isin(kept_weeks)].copy()
    week_map = {w: idx for idx, w in enumerate(kept_weeks)}
    clean_kept["week"] = clean_kept["cal_week"].map(week_map)

    agg = clean_kept.groupby(["StockCode", "week"], as_index=False).agg(
        units=("Quantity", "sum"),
        revenue=("revenue", "sum"),
    )
    agg["price"] = agg["revenue"] / agg["units"]

    # Sélection des vrais SKU (au moins un chiffre) présents avec units > 0 dans toutes les semaines
    has_digit = agg["StockCode"].str.contains(r"\d", regex=True)
    pos_agg = agg[has_digit & (agg["units"] > 0)]
    wk_counts = pos_agg.groupby("StockCode")["week"].nunique()
    dense_skus = sorted(wk_counts[wk_counts == n_weeks].index.tolist())
    if len(dense_skus) < 2:
        raise ValueError(f"Trop peu de produits denses ({len(dense_skus)}).")

    weekly = pos_agg[pos_agg["StockCode"].isin(dense_skus)][["StockCode", "week", "units", "price"]].rename(
        columns={"StockCode": "product_id"}
    )

    t0 = n_weeks - test_weeks
    train_prices = weekly[weekly["week"] < t0].groupby("product_id")["price"].median()

    desc_series = (
        clean_kept[clean_kept["StockCode"].isin(dense_skus)]
        .groupby("StockCode")["Description"]
        .agg(lambda s: s.dropna().mode().iloc[0] if len(s.dropna()) else "")
    )
    products = pd.DataFrame({"product_id": dense_skus})
    products["category"] = products["product_id"].map(desc_series).map(categorize_description)
    products["p_ref"] = products["product_id"].map(train_prices).astype(float)
    products["cost"] = cost_ratio * products["p_ref"]

    weekly = _leave_one_out_category_median(weekly, products, n_weeks)
    weekly = weekly[["product_id", "week", "units", "price", "comp_price"]].sort_values(
        ["product_id", "week"]
    ).reset_index(drop=True)

    if reviews_path is not None:
        reviews, rev_total, rev_dropped = _load_reviews_csv(reviews_path, dense_skus, n_weeks)
        rev_is_placeholder = False
    else:
        reviews = _build_placeholder_reviews(dense_skus)
        rev_total, rev_dropped = len(reviews), 0
        rev_is_placeholder = True

    meta = {
        "country": country,
        "raw_calendar_weeks": len(all_weeks),
        "partial_weeks_dropped": [str(all_weeks[0]), str(all_weeks[-1])],
        "zero_sales_weeks_dropped": zero_sales_weeks,
        "kept_weeks": n_weeks,
        "t0": t0,
        "n_products": len(dense_skus),
        "category_counts": products["category"].value_counts().to_dict(),
        "reviews_is_placeholder": rev_is_placeholder,
        "reviews_total_rows": rev_total,
        "reviews_kept_rows": len(reviews),
        "reviews_dropped_rows": rev_dropped,
    }
    return products, weekly, reviews, meta


def build_online_retail_world(
    csv_path: str | Path = "data/data.csv",
    test_weeks: int = 8,
    window: int = 8,
    seed: int = 42,
    country: str = "United Kingdom",
    reviews_path: str | Path | None = None,
) -> tuple[World, Config, dict]:
    """Construit un objet `World` (`simulatable=False`) prêt pour `Orchestrator`."""
    products, weekly, reviews, meta = load_online_retail_tables(
        csv_path=csv_path,
        test_weeks=test_weeks,
        country=country,
        reviews_path=reviews_path,
    )
    cfg = Config(seed=seed, n_products=len(products), n_weeks=meta["kept_weeks"], test_weeks=test_weeks, window=window)
    world = world_from_tables(cfg, products, weekly, reviews)
    return world, cfg, meta
