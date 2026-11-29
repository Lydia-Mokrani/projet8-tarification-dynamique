# Hypothèses et limites — Données réelles Online Retail (`data/data.csv`)

Ce document résume les choix d'adaptation implémentés dans [`ecom_agents/real_data.py`](../ecom_agents/real_data.py) pour brancher le jeu Kaggle *Online Retail* sur [`world_from_tables`](../ecom_agents/data.py) sans modifier les modules existants.

## 1. Périmètre et filtrage
- **Pays** : `Country == "United Kingdom"` uniquement (marché principal).
- **Transactions valides** : annulations exclues (`InvoiceNo` ne commençant pas par `"C"`), `Quantity > 0` et `UnitPrice > 0`.
- **Codes non-produits exclus** : les `StockCode` sans chiffre (ex. `DOT`, `M` dans les séries denses UK) sont écartés afin de ne garder que de véritables SKUs.
- **Prix hebdomadaire pondéré** : calculé par `(StockCode, week)` comme `revenue / units` (`sum(Quantity * UnitPrice) / sum(Quantity)`), et non en moyenne simple.

## 2. Calendrier, semaines partielles et fermeture de Noël
- L'historique brut couvre 54 semaines calendaires (`W-SUN`, du `2010-11-29/2010-12-05` au `2011-12-05/2011-12-11`).
- La **première** (`2010-11-29/2010-12-05`) et la **dernière** (`2011-12-05/2011-12-11`) semaines calendaires partielles sont supprimées.
- Les semaines sans aucune vente sont détectées et supprimées (`2010-12-27/2011-01-02`, fermeture hivernale).
- Les **`T = 51`** semaines restantes sont renumérotées consécutivement `0 .. 50`.
  - **Effet de décalage** : cette renumérotation ponte la semaine de fermeture entre l'indice `2` (`2010-12-20/2010-12-26`) et l'indice `3` (`2011-01-03/2011-01-09`), introduisant une approximation de 1 semaine sur les fenêtres glissantes traversant cette transition et sur la phase de `harmonics(w)` (`période = 52`).
- **Une seule année de données** : avec 51 semaines retenues, le jeu ne contient qu'un seul cycle saisonnier annuel.

## 3. Biais de sélection
- Seuls les produits ayant `units > 0` dans **chacune** des 51 semaines retenues (période de test `>= t0` incluse) sont conservés (`251` SKUs UK denses sur `253` StockCodes bruts avant exclusion de `DOT` et `M`).
- Ce filtre introduit un **biais de sélection / survivance** : les résultats de prévision ne portent que sur les références actives en continu sur l'ensemble de l'année, et non sur les produits intermittents ou à faible rotation.

## 4. Proxies, hypothèses et données externes (absentes de `data/data.csv`)
- **Catégories (`category`)** : dérivées de mots-clés sur `Description` (`sacs`, `cuisine`, `deco`, `rangement_papeterie`, `autres`), jamais du niveau de prix.
- **Prix catalogue (`p_ref`) et coût (`cost`)** : `p_ref` = médiane des prix hebdomadaires observés strictement sur `[:t0]` ; `cost = 0.60 * p_ref` (coûts absents du CSV).
- **Prix concurrent (`comp_price`) — proxy** : médiane hebdomadaire des prix des **autres** produits de la même catégorie (produit courant exclu). Il ne s'agit pas d'un relevé de concurrence externe réel.
- **Avis clients (`reviews`)** : avis Amazon fournis par le coéquipier (`reviews_for_project.csv`, 53 848 avis, chargés via `--reviews`). Ils sont rattachés à nos 251 produits **par catégorie uniquement** : les produits Amazon ne sont pas nos produits, donc le lien est une approximation. Le fichier ne contient aucun avis à 3 étoiles. 19 608 avis dont le texte figurait dans les données d'entraînement ou de test du modèle de réputation ont été retirés. Environ 95 % des avis avant la semaine 43 sont positifs, et 45 produits n'ont aucun avis négatif avant la semaine 43. Les 71 produits `sacs` et `autres` reçoivent des avis tirés au hasard dans d'autres catégories Amazon, sans lien réel avec eux. Sans l'option `--reviews`, une table factice (2 avis par produit à la semaine 0) est utilisée par défaut. **Le modèle DistilBERT fine-tuné peut être chargé via la variable d'environnement `REP_MODEL`, mais aucun run complet avec ce modèle n'a encore été vérifié : ne pas publier de métriques de réputation tant que ce n'est pas fait.**
- **Pas de backtest contrefactuel (`simulatable = False`)** : les politiques de prix (`backtest`, `reputation_quality`, `elasticity_quality`) ne sont pas évaluables sur données historiques réelles.
## 5. Limites supplémentaires
- **Coût arbitraire** : le CSV ne contient pas de coûts. Le coût est fixé à 60 % du prix de référence, donc toute analyse de marge dépend de cette hypothèse.
- **Prévision plus facile que sur un catalogue réel** : seuls les produits vendus chaque semaine sont gardés (251 SKUs). Les chiffres de précision ne s'appliquent pas aux produits intermittents.
- **Semaines de test** : les semaines [43, 51) ont été vues une première fois dans `run_real.py` avant l'évaluation finale. Elles correspondent à la saison pré-Noël (environ +23 % d'unités par rapport aux semaines d'entraînement).
- **Sous-estimation du pic de Noël** : sur le total hebdomadaire, les modèles appris (Ridge, LSTM) sous-estiment la demande, alors que la prévision naïve la suit mieux.