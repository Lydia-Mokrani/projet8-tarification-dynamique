from pathlib import Path

import numpy as np
import pandas as pd

from ecom_agents.config import Config
from ecom_agents.orchestrator import Orchestrator
from ecom_agents.real_data import build_online_retail_world, load_online_retail_tables


def _write_synthetic_retail_csv(path: Path) -> Path:
    """Crée un petit CSV Kaggle-like avec semaine partielle début/fin, semaine vide, annulation et non-UK."""
    weeks = pd.date_range("2011-01-03", periods=10, freq="W-MON")  # 10 lundis consécutifs
    rows = []

    def add(inv, code, desc, qty, dt, price, country="United Kingdom"):
        rows.append({
            "InvoiceNo": inv,
            "StockCode": code,
            "Description": desc,
            "Quantity": qty,
            "InvoiceDate": dt.strftime("%m/%d/%Y %H:%M"),
            "UnitPrice": price,
            "Country": country,
        })

    # Semaine 0 partielle (mercredi avant le premier lundi, sera supprimée)
    add("500000", "10001", "RED HEART HOLDER", 5, pd.Timestamp("2010-12-29 10:00"), 2.0)

    # Semaines intérieures : indice 2 = semaine sans vente (fermeture), autres semaines actives
    kept_idx = [0, 1, 3, 4, 5, 6, 7, 8]
    skus = [
        ("10001", "RED HEART HOLDER", 2.0),
        ("10002", "WHITE T-LIGHT HOLDER", 3.0),
        ("10003", "JUMBO SHOPPER BAG", 4.0),
        ("10004", "LUNCH BAG RETROSPOT", 5.0),
    ]
    for w_i in kept_idx:
        dt = weeks[w_i]
        for code, desc, base_p in skus:
            p_w = base_p * (1.0 + 0.05 * ((w_i + int(code[-1])) % 3 - 1))
            # 2 lignes à prix différents pour tester le prix pondéré revenue / units sur 10001
            if code == "10001" and w_i == 0:
                add(f"51{w_i}{code}", code, desc, 1, dt, 10.0)
                add(f"52{w_i}{code}", code, desc, 3, dt, 2.0)  # pondéré = (10 + 6) / 4 = 4.0 (vs simple = 6.0)
            else:
                add(f"51{w_i}{code}", code, desc, 10 + w_i, dt, p_w)
        # Code non-SKU sans chiffre présent partout (doit être exclu)
        add(f"59{w_i}", "DOT", "DOTCOM POSTAGE", 1, dt, 15.0)
        # Annulation et vente non-UK à ignorer
        add(f"C59{w_i}", "10001", "RED HEART HOLDER", 2, dt, 99.0)
        add(f"58{w_i}", "10001", "RED HEART HOLDER", 50, dt, 99.0, country="France")

    # Produit intermittent (manque semaine 4 -> doit être exclu)
    for w_i in [0, 1, 3, 5, 6, 7, 8]:
        add(f"53{w_i}", "10005", "INTERMITTENT MUG", 5, weeks[w_i], 2.5)

    # Dernière semaine partielle (lundi suivant, sera supprimée)
    add("599999", "10001", "RED HEART HOLDER", 5, weeks[9], 2.0)

    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_loader_rules_on_synthetic_csv(tmp_path):
    csv_path = _write_synthetic_retail_csv(tmp_path / "retail.csv")
    products, weekly, reviews, meta = load_online_retail_tables(csv_path, test_weeks=2)

    # 8 semaines retenues (10 semaines calendrier - 2 partielles - 1 vide + ajustement), renumérotées 0..7
    assert meta["kept_weeks"] == 8
    assert len(meta["zero_sales_weeks_dropped"]) == 1
    assert sorted(weekly["week"].unique().tolist()) == list(range(8))

    # Seuls les 4 vrais SKUs denses UK sont conservés (DOT et 10005 exclus)
    assert products["product_id"].tolist() == ["10001", "10002", "10003", "10004"]

    # Prix pondéré = revenue / units : (1*10 + 3*2) / (1 + 3) = 4.0 (et non 6.0)
    p_10001_w0 = weekly.loc[(weekly["product_id"] == "10001") & (weekly["week"] == 0), "price"].iloc[0]
    assert np.isclose(p_10001_w0, 4.0)

    # Catégories par Description et comp_price = prix de l'AUTRE produit de la même catégorie
    cats = dict(zip(products["product_id"], products["category"]))
    assert cats["10001"] == "deco" and cats["10002"] == "deco"
    assert cats["10003"] == "sacs" and cats["10004"] == "sacs"
    p_10002_w1 = weekly.loc[(weekly["product_id"] == "10002") & (weekly["week"] == 1), "price"].iloc[0]
    comp_10001_w1 = weekly.loc[(weekly["product_id"] == "10001") & (weekly["week"] == 1), "comp_price"].iloc[0]
    assert np.isclose(comp_10001_w1, p_10002_w1)

    # comp_price non constant
    comp_series = weekly.loc[weekly["product_id"] == "10001", "comp_price"].to_numpy()
    assert np.std(comp_series) > 0

    # cost = 0.60 * p_ref et plancher de marge < p_ref pour chaque produit
    cfg = Config()
    assert np.allclose(products["cost"], 0.60 * products["p_ref"])
    assert np.all(products["cost"] * (1 + cfg.min_margin) < products["p_ref"])

    # Avis placeholder équilibrés (2 par produit, week=0, notes 5 et 1)
    assert len(reviews) == 2 * len(products)
    assert (reviews["week"] == 0).all()
    assert set(reviews["rating"]) == {1, 5}


def test_reviews_csv_loading_and_placeholder_default(tmp_path):
    csv_path = _write_synthetic_retail_csv(tmp_path / "retail.csv")
    rev_path = tmp_path / "reviews.csv"
    pd.DataFrame([
        {"product_id": "10001", "week": 0, "text": "great sturdy product", "rating": 5},
        {"product_id": "10002", "week": 1, "text": "poor flimsy item", "rating": 1},
        {"product_id": "UNKNOWN_999", "week": 0, "text": "unknown sku", "rating": 5},
        {"product_id": "DOT", "week": 0, "text": "service code excluded", "rating": 1},
    ]).to_csv(rev_path, index=False)

    # Avec reviews_path : colonnes exactes, IDs inconnus supprimés, mapping conservé dans world_from_tables
    _, _, rev_loaded, meta = load_online_retail_tables(csv_path, test_weeks=2, reviews_path=rev_path)
    assert list(rev_loaded.columns) == ["product_id", "week", "text", "rating"]
    assert rev_loaded["product_id"].tolist() == ["10001", "10002"]
    assert meta["reviews_is_placeholder"] is False
    assert meta["reviews_total_rows"] == 4
    assert meta["reviews_kept_rows"] == 2
    assert meta["reviews_dropped_rows"] == 2

    world_with_rev, _, _ = build_online_retail_world(csv_path, test_weeks=2, window=2, reviews_path=rev_path)
    assert world_with_rev.reviews["product_id"].tolist() == [0, 1]

    # Sans reviews_path : placeholder conservé par défaut
    products_def, _, rev_def, meta_def = load_online_retail_tables(csv_path, test_weeks=2)
    assert meta_def["reviews_is_placeholder"] is True
    assert len(rev_def) == 2 * len(products_def)
    assert (rev_def["week"] == 0).all()


def test_real_online_retail_uk_world_and_light_pipeline():
    csv_path = Path("data/data.csv")
    if not csv_path.exists():
        return

    world, cfg, meta = build_online_retail_world(csv_path, test_weeks=8, window=8, seed=42)
    assert world.simulatable is False
    assert meta["country"] == "United Kingdom"
    assert meta["kept_weeks"] == 51
    assert cfg.n_weeks == 51
    assert cfg.n_products == 251
    assert len(meta["zero_sales_weeks_dropped"]) == 1
    assert np.all(np.isfinite(world.units_hist)) and np.all(world.units_hist > 0)
    assert np.all(np.isfinite(world.price_hist)) and np.all(world.price_hist > 0)
    assert np.all(np.isfinite(world.comp_price)) and np.all(world.comp_price > 0)
    assert np.all(world.comp_price.std(axis=1) > 0)
    assert np.allclose(world.cost, 0.60 * world.p_ref)
    assert np.all(world.cost * (1 + cfg.min_margin) < world.p_ref)

    orch = Orchestrator(cfg, world, "light").fit()
    ev = orch.demand.forecast_eval(world, orch.rep_hat)
    assert all(np.isfinite(v) and v >= 0 for v in ev.values())

    state = orch.initial_state()
    prices, dec = orch.decide(orch.t0, state)
    assert prices.shape == (cfg.n_products,)
    assert np.all(np.isfinite(prices))
    assert np.all(prices >= np.round(world.cost * (1 + cfg.min_margin), 2) - 1e-9)
