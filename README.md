# project-backtesting-crypo-strats

Moteur de backtesting orienté objet en Python pour la conception, l'exécution et l'évaluation de stratégies d'investissement **long-only** sur crypto-actifs.

> **Note :** Cette documentation couvre l'architecture cœur du projet (`data`, `strategy`, `backtest` et modules transverses). Le module `interface` n'est pas abordé ici.

---

## Sommaire

1. [Vue d'ensemble et architecture](#1-vue-densemble-et-architecture)
2. [Installation et prérequis](#2-installation-et-prérequis)
3. [Conventions et garde-fous méthodologiques](#3-conventions-et-garde-fous-méthodologiques)
4. [Module `data` — Acquisition, cache et chargement](#4-module-data--acquisition-cache-et-chargement)
5. [Module `strategy` — Sélection, pondération et contraintes](#5-module-strategy--sélection-pondération-et-contraintes)
6. [Module `backtest` — Simulation et analyse des résultats](#6-module-backtest--simulation-et-analyse-des-résultats)
7. [Modules transverses (`exceptions`, `decorators`, `utils`)](#7-modules-transverses-exceptions-decorators-utils)
8. [Exemple complet de bout en bout](#8-exemple-complet-de-bout-en-bout)

---

## 1. Vue d'ensemble et architecture

Le projet est organisé autour de **trois modules découplés** qui s'enchaînent selon un pipeline linéaire :

```mermaid
flowchart LR
    subgraph Data["1. Module data"]
        CG["CoinGeckoData (univers, thèmes, market caps)"]
        BN["BinanceData (prix quotidiens)"]
        API["APILoader"]
        CSV["CSVLoader"]
        DL["DataLoader (ABC)"]
        CG --> API
        BN --> API
        API -.->|export CSV| CSV
        API --> DL
        CSV --> DL
    end

    subgraph Strategy["2. Module strategy"]
        SEL["Selector (TopMarketCap / TopMomentum)"]
        WGT["Weighting (Equal / MarketCap / InverseVol)"]
        CON["Constraints (cap_weight)"]
        STR["Strategy"]
        SEL --> STR
        WGT --> STR
        CON --> STR
    end

    subgraph Backtest["3. Module backtest"]
        BT["Backtest / run_backtest"]
        RES["BacktestResult (track_record, poids, métriques, CSV)"]
        BT --> RES
    end

    DL --> BT
    STR --> BT
```

### Arborescence du projet

```text
project-backtesting-crypo-strats/
├── pyproject.toml                         # Dépendances et métadonnées du projet
├── uv.lock                                # Verrouillage des dépendances (uv)
├── README.md
├── data_cache/                            # Cache local et exports CSV (mapping, market caps, prix...)
└── src/
    └── backtesting_crypto_strats/
        ├── __init__.py
        ├── __main__.py                    # Script d'exemple complet (data -> strategy -> backtest)
        ├── exceptions.py                  # Hiérarchie d'exceptions métier
        ├── decorators.py                  # Décorateurs rate_limit et retry pour les appels API
        ├── utils.py                       # Helpers de dates UTC et troncature anti-look-ahead (past_data)
        ├── data/
        │   ├── api_downloader/
        │   │   ├── api_data.py            # Classe abstraite APIData (client, retry, cache CSV)
        │   │   ├── coingecko_data.py      # CoinGeckoData (tickers Binance, thèmes, market caps)
        │   │   └── binance_data.py        # BinanceData (historiques de prix 1D)
        │   └── data_loaders/
        │       ├── data_loader.py         # Interface abstraite DataLoader (contrat unique)
        │       ├── api_loader.py          # APILoader (données en direct + export CSV)
        │       └── csv_loader.py          # CSVLoader (lecture hors-ligne depuis data_cache)
        ├── strategy/
        │   ├── selection.py               # Selector (ABC), TopMarketCap, TopMomentum
        │   ├── weighting.py               # Weighting (ABC), EqualWeighting, MarketCapWeighting, InverseVolatilityWeighting
        │   ├── contraintes.py             # Constraints (plafonnement des poids)
        │   └── strategy.py                # Strategy (composition et calcul des poids cibles à J-1)
        └── backtest/
            ├── backtest.py                # Backtest, run_backtest, FREQUENCIES
            └── result.py                  # BacktestResult (métriques, export CSV, affichage)
```

### Principes de conception POO

- **Inversion de dépendance (`DataLoader`)** : le moteur de backtest ne dépend que de la classe abstraite `DataLoader`. Basculer entre une source en direct (`APILoader`) et des fichiers locaux (`CSVLoader`) se fait uniquement via la configuration, sans modifier le moteur.
- **Composition modulaire (`Strategy`)** : une stratégie est assemblée en combinant librement un `Selector`, un `Weighting` et des `Constraints`. L'ajout d'une nouvelle règle de sélection ou de pondération consiste simplement à créer une nouvelle sous-classe.
- **Factorisation des appels réseau (`APIData`)** : `CoinGeckoData` et `BinanceData` partagent la gestion du cache CSV, du `rate_limit` et du `retry`.

---

## 2. Installation et prérequis

- **Python** : `>= 3.9`
- **Dépendances principales** : `pandas`, `pycoingecko`, `python-binance`, `binance`, `pytest`

### Installation avec `uv` (recommandé)

```bash
uv sync
```

### Installation avec `pip`

```bash
pip install -e .
```

### Variables d'environnement optionnelles

- `COINGECKO_API_KEY` : clé API Demo CoinGecko (optionnelle).
  - Sans clé : limite fixée automatiquement à **5 appels/minute**.
  - Avec clé : limite relevée à **30 appels/minute**.

```bash
export COINGECKO_API_KEY="votre_cle_api"
```

---

## 3. Conventions et garde-fous méthodologiques

Toutes les composantes du projet respectent des conventions strictes :

1. **Format uniforme des séries temporelles** :
   - **Index** : `pd.DatetimeIndex` nommé `"date"`, **sans fuseau horaire (`tz-naive`)**, normalisé à **minuit UTC**.
   - **Colonnes** : identifiants CoinGecko (`coin_id`, ex. `"bitcoin"`, `"ethereum"`). Les modules `strategy` et `backtest` ne manipulent jamais directement les tickers Binance (`BTCUSDC`, etc.).
2. **Absence de look-ahead bias (biais d'anticipation)** :
   - Les données du jour en cours (bougie quotidienne non clôturée) sont systématiquement exclues (`<= _yesterday()`).
   - À toute date de rebalancement $J$, `Strategy.target_weights` tronque `prices` et `caps` à **$J-1$ inclus** via `past_data(df, date)`.
3. **Intégrité des historiques de market cap** :
   - L'API publique / Demo de CoinGecko limite l'historique de capitalisation à **365 jours** (`MAX_MARKET_CAP_DAYS = 365`).
   - Les dates situées avant cette fenêtre restent à `NaN` dans le backtest (aucun remplissage rétroactif artificiel).
4. **Calendrier crypto** :
   - Les crypto-actifs cotant 7j/7, le calendrier de simulation est quotidien (`freq="D"`) et les métriques annualisées utilisent **365 jours/an** (`DAYS_PER_YEAR = 365`).

---

## 4. Module `data` — Acquisition, cache et chargement

Le module `data` est divisé en deux couches :

- **`data/api_downloader/`** : clients bas niveau qui interrogent CoinGecko et Binance et gèr# project-backtesting-crypo-strats

Moteur de backtesting orienté objet en Python pour la conception, l'exécution et l'évaluation de stratégies d'investissement **long-only** sur crypto-actifs.

> **Note :** Cette documentation couvre l'architecture cœur du projet (`data`, `strategy`, `backtest` et modules transverses). Le module `interface` n'est pas abordé ici.

---

## Sommaire

1. [Vue d'ensemble et architecture](#1-vue-densemble-et-architecture)
2. [Installation et prérequis](#2-installation-et-prérequis)
3. [Conventions et garde-fous méthodologiques](#3-conventions-et-garde-fous-méthodologiques)
4. [Module `data` — Acquisition, cache et chargement](#4-module-data--acquisition-cache-et-chargement)
5. [Module `strategy` — Sélection, pondération et contraintes](#5-module-strategy--sélection-pondération-et-contraintes)
6. [Module `backtest` — Simulation et analyse des résultats](#6-module-backtest--simulation-et-analyse-des-résultats)
7. [Modules transverses (`exceptions`, `decorators`, `utils`)](#7-modules-transverses-exceptions-decorators-utils)
8. [Exemple complet de bout en bout](#8-exemple-complet-de-bout-en-bout)

---

## 1. Vue d'ensemble et architecture

Le projet est organisé autour de **trois modules découplés** qui s'enchaînent selon un pipeline linéaire :

```mermaid
flowchart LR
    subgraph Data["1. Module data"]
        CG["CoinGeckoData (univers, thèmes, market caps)"]
        BN["BinanceData (prix quotidiens)"]
        API["APILoader"]
        CSV["CSVLoader"]
        DL["DataLoader (ABC)"]
        CG --> API
        BN --> API
        API -.->|export CSV| CSV
        API --> DL
        CSV --> DL
    end

    subgraph Strategy["2. Module strategy"]
        SEL["Selector (TopMarketCap / TopMomentum)"]
        WGT["Weighting (Equal / MarketCap / InverseVol)"]
        CON["Constraints (cap_weight)"]
        STR["Strategy"]
        SEL --> STR
        WGT --> STR
        CON --> STR
    end

    subgraph Backtest["3. Module backtest"]
        BT["Backtest / run_backtest"]
        RES["BacktestResult (track_record, poids, métriques, CSV)"]
        BT --> RES
    end

    DL --> BT
    STR --> BT
```

### Arborescence du projet

```text
project-backtesting-crypo-strats/
├── pyproject.toml                         # Dépendances et métadonnées du projet
├── uv.lock                                # Verrouillage des dépendances (uv)
├── README.md
├── data_cache/                            # Cache local et exports CSV (mapping, market caps, prix...)
└── src/
    └── backtesting_crypto_strats/
        ├── __init__.py
        ├── __main__.py                    # Script d'exemple complet (data -> strategy -> backtest)
        ├── exceptions.py                  # Hiérarchie d'exceptions métier
        ├── decorators.py                  # Décorateurs rate_limit et retry pour les appels API
        ├── utils.py                       # Helpers de dates UTC et troncature anti-look-ahead (past_data)
        ├── data/
        │   ├── api_downloader/
        │   │   ├── api_data.py            # Classe abstraite APIData (client, retry, cache CSV)
        │   │   ├── coingecko_data.py      # CoinGeckoData (tickers Binance, thèmes, market caps)
        │   │   └── binance_data.py        # BinanceData (historiques de prix 1D)
        │   └── data_loaders/
        │       ├── data_loader.py         # Interface abstraite DataLoader (contrat unique)
        │       ├── api_loader.py          # APILoader (données en direct + export CSV)
        │       └── csv_loader.py          # CSVLoader (lecture hors-ligne depuis data_cache)
        ├── strategy/
        │   ├── selection.py               # Selector (ABC), TopMarketCap, TopMomentum
        │   ├── weighting.py               # Weighting (ABC), EqualWeighting, MarketCapWeighting, InverseVolatilityWeighting
        │   ├── contraintes.py             # Constraints (plafonnement des poids)
        │   └── strategy.py                # Strategy (composition et calcul des poids cibles à J-1)
        └── backtest/
            ├── backtest.py                # Backtest, run_backtest, FREQUENCIES
            └── result.py                  # BacktestResult (métriques, export CSV, affichage)
```

### Principes de conception POO

- **Inversion de dépendance (`DataLoader`)** : le moteur de backtest ne dépend que de la classe abstraite `DataLoader`. Basculer entre une source en direct (`APILoader`) et des fichiers locaux (`CSVLoader`) se fait uniquement via la configuration, sans modifier le moteur.
- **Composition modulaire (`Strategy`)** : une stratégie est assemblée en combinant librement un `Selector`, un `Weighting` et des `Constraints`. L'ajout d'une nouvelle règle de sélection ou de pondération consiste simplement à créer une nouvelle sous-classe.
- **Factorisation des appels réseau (`APIData`)** : `CoinGeckoData` et `BinanceData` partagent la gestion du cache CSV, du `rate_limit` et du `retry`.

---

## 2. Installation et prérequis

- **Python** : `>= 3.9`
- **Dépendances principales** : `pandas`, `pycoingecko`, `python-binance`, `binance`, `pytest`

### Installation avec `uv` (recommandé)

```bash
uv sync
```

### Installation avec `pip`

```bash
pip install -e .
```

### Variables d'environnement optionnelles

- `COINGECKO_API_KEY` : clé API Demo CoinGecko (optionnelle).
  - Sans clé : limite fixée automatiquement à **5 appels/minute**.
  - Avec clé : limite relevée à **30 appels/minute**.

```bash
export COINGECKO_API_KEY="votre_cle_api"
```

---

## 3. Conventions et garde-fous méthodologiques

Toutes les composantes du projet respectent des conventions strictes :

1. **Format uniforme des séries temporelles** :
   - **Index** : `pd.DatetimeIndex` nommé `"date"`, **sans fuseau horaire (`tz-naive`)**, normalisé à **minuit UTC**.
   - **Colonnes** : identifiants CoinGecko (`coin_id`, ex. `"bitcoin"`, `"ethereum"`). Les modules `strategy` et `backtest` ne manipulent jamais directement les tickers Binance (`BTCUSDC`, etc.).
2. **Absence de look-ahead bias (biais d'anticipation)** :
   - Les données du jour en cours (bougie quotidienne non clôturée) sont systématiquement exclues (`<= _yesterday()`).
   - À toute date de rebalancement $J$, `Strategy.target_weights` tronque `prices` et `caps` à **$J-1$ inclus** via `past_data(df, date)`.
3. **Intégrité des historiques de market cap** :
   - L'API publique / Demo de CoinGecko limite l'historique de capitalisation à **365 jours** (`MAX_MARKET_CAP_DAYS = 365`).
   - Les dates situées avant cette fenêtre restent à `NaN` dans le backtest (aucun remplissage rétroactif artificiel).
4. **Calendrier crypto** :
   - Les crypto-actifs cotant 7j/7, le calendrier de simulation est quotidien (`freq="D"`) et les métriques annualisées utilisent **365 jours/an** (`DAYS_PER_YEAR = 365`).

---

## 4. Module `data` — Acquisition, cache et chargement

Le module `data` est divisé en deux couches :

- **`data/api_downloader/`** : clients bas niveau qui interrogent CoinGecko, Binance et le cache local.
- **`data/data_loaders/`** : loaders haut niveau qui exposent l'interface unifiée `DataLoader` consommée par le reste du projet.

### 4.1. Couche `api_downloader`

#### `APIData` (`src/backtesting_crypto_strats/data/api_downloader/api_data.py`)

Classe mère abstraite de `CoinGeckoData` et `BinanceData` :
- Déclare `_client` (abstrait) pour l'initialisation du client API.
- Centralise `_raw_call(endpoint, **kwargs)` et `_safe_call(endpoint, **kwargs)` (encapsulé avec `@retry(attempts=3, backoff=20.0)` et `rate_limit`).
- Fournit `_load_cache_file()` et `_load_cached_series(symbol)` pour la lecture des caches CSV.

#### `CoinGeckoData` (`src/backtesting_crypto_strats/data/api_downloader/coingecko_data.py`)

Gère l'univers, le mapping vers Binance, les thèmes/catégories et les historiques de capitalisation.

- **Initialisation** :
  ```python
  CoinGeckoData(
      cache_dir=DEFAULT_CACHE_DIR,  # <racine>/data_cache
      quote="USDC",                 # devise de cotation des paires Binance
      api_key=None,                 # sinon lit COINGECKO_API_KEY
  )
  ```
- **Fichiers gérés dans `cache_dir`** :
  - `mapping.csv` : table de correspondance `coin_id`, `base`, `binance_symbol`, `volume_usd`.
  - `market_cache.csv` : cache incrémental des market caps quotidiennes (en USD).
- **Méthodes clés** :
  - `fetch_binance_tickers(max_pages=50)` : récupère les paires cotées en `quote` sur Binance, élimine les tickers anormaux (`is_anomaly`) ou périmés (`is_stale`), ne conserve que la paire au plus fort `volume_usd` par `coin_id`, puis enregistre `mapping.csv`.
  - `get_categories()` : renvoie la liste des thèmes CoinGecko (`category_id`, `name`).
  - `get_theme_members(category_id)` : renvoie les membres actuels d'un thème (`coin_id`, `symbol`, `name`, `market_cap_now`, `market_cap_rank`, `category_id`). Lève `UnknownThemeError` si le thème n'existe pas.
  - `fetch_market_cap_history(coin_id, days=365)` : récupère la série quotidienne de market cap d'un actif (lève `MarketCapHistoryError` si `days > 365`).
  - `get_market_caps(coin_ids)` : met à jour le cache de façon incrémentale et **ne retourne que les actifs ayant un historique complet** sur la fenêtre `[hier - 363j, hier]`.
  - `get_universe()` / `get_theme_universe(category_id=None)` : retourne uniquement les actifs Binance disposant d'un historique de market cap complet.

#### `BinanceData` (`src/backtesting_crypto_strats/data/api_downloader/binance_data.py`)

Gère la récupération et la mise en cache des prix de clôture quotidiens (`1d`).

- **Initialisation** :
  ```python
  BinanceData(
      cache_dir=DEFAULT_CACHE_DIR,
      api_key=None,
      api_secret=None,
      calls_per_min=60,
  )
  ```
- **Fichiers gérés dans `cache_dir`** :
  - `mapping.csv` : lu pour convertir chaque `coin_id` en `binance_symbol`.
  - `historical_prices.csv` : cache local des prix de clôture quotidiens (colonnes = `coin_id`).
- **Méthodes clés** :
  - `fetch_price_history(coin_id, start_date, end_date=None)` : interroge `get_historical_klines` (intervalle `1d`), extrait le prix de clôture, supprime la journée en cours et traduit les codes Binance (`418`, `429`, `-1003` -> `APIRateLimitError` ; `-1121` -> `MissingDataError`).
  - `get_historical_prices(coin_ids, start_date, end_date=None)` : ne télécharge que les plages de dates manquantes par rapport au cache en mémoire (`_missing_ranges`), sans modifier le fichier sur disque.
  - `save_prices(df)` : fusionne les nouveaux prix dans `historical_prices.csv` via `combine_first` (sans écraser les données déjà stockées).

---

### 4.2. Couche `data_loaders`

#### `DataLoader` (`src/backtesting_crypto_strats/data/data_loaders/data_loader.py`)

Classe mère abstraite définissant le contrat commun à toutes les sources de données :

| Méthode | Retour | Description |
| :--- | :--- | :--- |
| `get_universe()` | `pd.DataFrame` | Univers investissable (`coin_id`, `base`, `binance_symbol`, `volume_usd`). |
| `get_categories()` | `pd.DataFrame` | Thèmes disponibles (`category_id`, `name`). |
| `get_theme_members(category_id)` | `pd.DataFrame` | Membres d'un thème (`coin_id`, `symbol`, `name`, `market_cap_now`, ...). |
| `get_theme_universe(category_id=None)` | `pd.DataFrame` | Univers restreint aux membres d'un thème (ou univers complet si `None`). |
| `get_market_caps(coin_ids)` | `pd.DataFrame` | Market caps quotidiennes en USD (`index=date`, `columns=coin_id`). |
| `get_historical_prices(coin_ids, start, end=None)` | `pd.DataFrame` | Prix de clôture quotidiens (`index=date`, `columns=coin_id`). |

#### `APILoader` (`src/backtesting_crypto_strats/data/data_loaders/api_loader.py`)

Combine `CoinGeckoData` et `BinanceData` derrière l'interface `DataLoader` :

- **Validation croisée (`_build_universe`)** : `get_universe()` et `get_theme_universe(theme)` vérifient que chaque actif retenu possède **à la fois** des market caps complètes et des prix Binance complets sur l'ensemble des dates.
- **Export hors-ligne (`update_csv()`)** : génère l'ensemble des fichiers CSV nécessaires au fonctionnement de `CSVLoader` dans `cache_dir` :
  - `universe.csv`
  - `categories.csv`
  - `market_caps.csv`
  - `historical_prices.csv`

#### `CSVLoader` (`src/backtesting_crypto_strats/data/data_loaders/csv_loader.py`)

Implémentation 100 % locale (aucun appel réseau) relisant les fichiers présents dans `cache_dir` :

- Supporte les fichiers globaux (`universe.csv`, `historical_prices.csv`, `market_caps.csv`, `categories.csv`) ainsi que les exports thématiques (`universe_<theme>.csv`, `historical_prices_<theme>.csv`, `theme_members_<category_id>.csv`).
- Applique le même filtre de complétude de 365 jours sur `market_caps.csv`.

### 4.3. Utilisation du module `data`

#### En direct via `APILoader` + export CSV

```python
from pathlib import Path
from src.backtesting_crypto_strats.data.data_loaders.api_loader import APILoader

loader = APILoader(
    cache_dir=Path("data_cache"),
    quote="USDC",
    # coingecko_api_key="...",   # optionnel (sinon COINGECKO_API_KEY)
    # binance_calls_per_min=60,
)

# 1. Mettre à jour et exporter tous les CSV locaux (pour un usage ultérieur hors-ligne)
exported_paths = loader.update_csv()

# 2. Récupérer l'univers complet (ou filtré par thème)
universe = loader.get_universe()
# universe_defi = loader.get_theme_universe("decentralized-finance-defi")
coin_ids = universe["coin_id"].tolist()

# 3. Récupérer les séries temporelles
caps = loader.get_market_caps(coin_ids)
prices = loader.get_historical_prices(
    coin_ids,
    start=caps.index.min(),
    end=caps.index.max(),
)
```

#### En mode hors-ligne via `CSVLoader`

```python
from pathlib import Path
from src.backtesting_crypto_strats.data.data_loaders.csv_loader import CSVLoader

loader = CSVLoader(cache_dir=Path("data_cache"))

universe = loader.get_universe()
coin_ids = universe["coin_id"].tolist()
caps = loader.get_market_caps(coin_ids)
prices = loader.get_historical_prices(coin_ids, start=caps.index.min(), end=caps.index.max())
```

---

## 5. Module `strategy` — Sélection, pondération et contraintes

Le module `strategy` permet de définir une stratégie d'allocation long-only en combinant trois composants indépendants : un **sélecteur**, un **schéma de pondération** et des **contraintes**.

### 5.1. Sélecteurs (`strategy/selection.py`)

Tous les sélecteurs héritent de la classe abstraite `Selector` et implémentent `select(prices, caps) -> list[str]`.

| Classe | Paramètres | Logique de sélection | Exceptions possibles |
| :--- | :--- | :--- | :--- |
| `TopMarketCap` | `n_assets: int = 10` | Sélectionne les `n_assets` actifs aux plus fortes market caps à $J-1$ parmi ceux disposant d'un prix non nul à $J-1$. | `MarketCapHistoryError` si aucune market cap n'est disponible. |
| `TopMomentum` | `n_assets: int = 10`<br>`lookback: int = 30` | Calcule le rendement cumulé sur les `lookback` derniers jours ($\frac{P_{\text{fin}}}{P_{\text{début}}} - 1$) sur les actifs sans `NaN` dans la fenêtre, et retient les `n_assets` meilleurs. | `MissingDataError` si moins de `lookback` jours ou aucun actif complet. |

### 5.2. Pondérations (`strategy/weighting.py`)

Toutes les pondérations héritent de la classe abstraite `Weighting` et implémentent `weigh(prices, caps, assets) -> pd.Series` (somme des poids égale à 1).

| Classe | Paramètres | Logique de pondération | Exceptions possibles |
| :--- | :--- | :--- | :--- |
| `EqualWeighting` | — | Équipondération : $w_i = \frac{1}{N}$. | — |
| `MarketCapWeighting` | — | Proportionnelle à la market cap à $J-1$ : $w_i = \frac{\text{MC}_i}{\sum_j \text{MC}_j}$. | `MarketCapHistoryError` si une market cap manque pour un actif sélectionné. |
| `InverseVolatilityWeighting` | `lookback: int = 30` | Inversement proportionnelle à la volatilité des rendements quotidiens sur `lookback` jours : $w_i = \frac{1 / \sigma_i}{\sum_j (1 / \sigma_j)}$. | `MissingDataError` si historique incomplet ou volatilité nulle. |

### 5.3. Contraintes (`strategy/contraintes.py`)

La dataclass `Constraints` applique des contraintes post-pondération :

- **`cap_weight: float | None = None`** : poids maximal autorisé par actif (ex. `0.20` pour 20 %).
- **`apply_cap_weight(weights, weighting=None, prices=None, caps=None)`** :
  - Vérifie la faisabilité mathématique (`cap_weight * len(weights) >= 1`, sinon lève `ValueError`).
  - Plafonne de manière itérative tout actif dépassant `cap_weight` et redistribue l'excédent sur les actifs sous le plafond (en réappliquant le schéma `weighting.weigh(...)` si fourni, sinon proportionnellement à leurs poids courants), jusqu'à convergence.

### 5.4. Assemblage : classe `Strategy` (`strategy/strategy.py`)

```python
@dataclass
class Strategy:
    selector: Selector
    weighting: Weighting
    constraints: Constraints = field(default_factory=Constraints)
```

Sa méthode `target_weights(prices, caps, date) -> pd.Series` exécute quatre étapes dans l'ordre :
1. **Protection anti-look-ahead** : appelle `past_data(prices, date)` et `past_data(caps, date)` pour ne garder que les données jusqu'à **$J-1$**.
2. **Sélection** : `assets = self.selector.select(prices, caps)`.
3. **Pondération** : `weights = self.weighting.weigh(prices, caps, assets)`.
4. **Contraintes** : applique `apply_cap_weight(...)` si `cap_weight` est renseigné et `< 1`.

### 5.5. Utilisation du module `strategy`

```python
import pandas as pd
from src.backtesting_crypto_strats.strategy.selection import TopMarketCap, TopMomentum
from src.backtesting_crypto_strats.strategy.weighting import (
    EqualWeighting,
    MarketCapWeighting,
    InverseVolatilityWeighting,
)
from src.backtesting_crypto_strats.strategy.contraintes import Constraints
from src.backtesting_crypto_strats.strategy.strategy import Strategy

# Exemple 1 : Top 10 Momentum (30j), pondération inverse-volatilité (30j), plafonnée à 20 %
strat_mom_ivol = Strategy(
    selector=TopMomentum(n_assets=10, lookback=30),
    weighting=InverseVolatilityWeighting(lookback=30),
    constraints=Constraints(cap_weight=0.20),
)

# Exemple 2 : Top 10 Market Cap, pondération Market Cap, plafonnée à 15 %
strat_mcap = Strategy(
    selector=TopMarketCap(n_assets=10),
    weighting=MarketCapWeighting(),
    constraints=Constraints(cap_weight=0.15),
)

# Exemple 3 : Top 10 Market Cap équipondéré sans contrainte additionnelle
strat_ew = Strategy(
    selector=TopMarketCap(n_assets=10),
    weighting=EqualWeighting(),
)

# Appel ponctuel pour une date de rebalancement donnée (utilisera les données jusqu'au 2026-06-30)
weights = strat_mcap.target_weights(prices, caps, date=pd.Timestamp("2026-07-01"))
print(weights)
```

### 5.6. Étendre le module `strategy`

Pour ajouter un nouveau critère de sélection ou de pondération, il suffit d'hériter de `Selector` ou `Weighting` (en exposant un attribut `lookback` si la règle requiert une fenêtre de warmup supérieure à 1 jour, afin que le moteur de backtest la détecte automatiquement) :

```python
from dataclasses import dataclass
import pandas as pd
from src.backtesting_crypto_strats.strategy.selection import Selector

@dataclass
class LowVolatilitySelector(Selector):
    n_assets: int = 10
    lookback: int = 30  # pris en compte automatiquement par Backtest._required_history_days()

    def select(self, prices: pd.DataFrame, caps: pd.DataFrame) -> list[str]:
        window = prices.iloc[-self.lookback:].dropna(axis=1)
        vol = window.pct_change().iloc[1:].std()
        return list(vol.nsmallest(self.n_assets).index)
```

---

## 6. Module `backtest` — Simulation et analyse des résultats

Le module `backtest` exécute la simulation quotidienne d'une `Strategy` sur une période donnée à partir d'un dictionnaire de configuration, puis renvoie un objet `BacktestResult`.

### 6.1. Configuration du backtest (`backtest/backtest.py`)

Le point d'entrée recommandé est la fonction `run_backtest(config: dict) -> BacktestResult` (qui instancie `Backtest(config)` et appelle `.run()`).

#### Paramètres du dictionnaire `config`

| Clé | Obligatoire | Type | Défaut | Description |
| :--- | :---: | :--- | :--- | :--- |
| `start` | Oui | `str \| datetime \| pd.Timestamp` | — | Date de début de la simulation (normalisée à minuit). |
| `end` | Oui | `str \| datetime \| pd.Timestamp` | — | Date de fin (strictement postérieure à `start`). |
| `universe` | Oui | `pd.DataFrame` | — | Univers d'actifs contenant une colonne `coin_id`. |
| `strategy` | Oui | `Strategy` | — | Instance de stratégie à simuler. |
| `rebalancing` | Oui | `str` | — | Fréquence de rebalancement : `"daily"`, `"weekly"`, `"monthly"`, `"quarterly"`. |
| `source` | Oui | `DataLoader` | — | Source de données (`APILoader` ou `CSVLoader`). |
| `initial_value` | Non | `float` | `100.0` | Valeur initiale du portefeuille (`> 0`). |
| `risk_free_rate` | Non | `float` | `0.0` | Taux sans risque annualisé utilisé pour le ratio de Sharpe. |

#### Fréquences de rebalancement (`FREQUENCIES`)

- `"daily"` -> `"D"` (chaque jour)
- `"weekly"` -> `"W-MON"` (chaque lundi)
- `"monthly"` -> `"MS"` (1er jour de chaque mois)
- `"quarterly"` -> `"QS"` (1er jour de chaque trimestre)

> La date `start` est **toujours ajoutée** à l'ensemble des dates de rebalancement afin d'investir le portefeuille dès le premier jour.

### 6.2. Déroulement interne d'une simulation (`Backtest.run()`)

1. **Calcul de la période de warmup (`_required_history_days`)** :
   Détermine automatiquement le nombre de jours d'historique nécessaires avant `start` :
   $$\text{warmup} = \max(\text{selector.lookback},\ \text{weighting.lookback},\ 1)$$
2. **Chargement et alignement (`_load_data`)** :
   - Charge les prix sur `[start - warmup, end]` et vérifie que les données couvrent bien jusqu'à `end`.
   - Charge les market caps disponibles (sans échouer si indisponibles pour une stratégie purement basée sur les prix) et réindexe `prices` et `caps` sur un calendrier quotidien continu (`freq="D"`).
3. **Boucle de simulation quotidienne** (pour chaque jour $t \in [\text{start}, \text{end}]$) :
   - **Valorisation et dérive des poids** (si le portefeuille est déjà investi) :
     - Calcule le facteur de croissance $g_t = 1 + \sum_i w_{i, t-1} r_{i, t}$ où $r_{i, t}$ est le rendement quotidien (`pct_change(fill_method=None)`). Lève `MissingDataError` si le prix d'un actif détenu est manquant.
     - Met à jour la valeur du portefeuille : $V_t = V_{t-1} \times g_t$.
     - Met à jour les poids dérivés (quantités constantes entre deux rebalancements) :
       $$w^{\text{dérivé}}_{i, t} = \frac{w_{i, t-1} (1 + r_{i, t})}{g_t}$$
   - **Rebalancement** (si $t$ est une date de rebalancement) :
     - Filtre les actifs éligibles (`_eligible_assets`) disposant de `warmup` jours de prix continus sans `NaN` jusqu'à $t - 1$.
     - Calcule les nouveaux poids cibles via `strategy.target_weights(prices[eligible], caps[eligible], t)`.
     - Calcule le **turnover simple** (à partir du second rebalancement) :
       $$\text{Turnover}_t = \frac{1}{2} \sum_i \left| w^{\text{cible}}_{i, t} - w^{\text{dérivé}}_{i, t} \right|$$
     - Remplace les poids courants par les nouveaux poids cibles et les enregistre dans `target_weights`.
   - Enregistre $V_t$ dans `track_record` et les poids de fin de journée dans `daily_weights`.

### 6.3. Exploitation des résultats (`BacktestResult` — `backtest/result.py`)

`run_backtest(config)` retourne une instance de `BacktestResult` contenant :

- `track_record: pd.Series` — évolution quotidienne de la valeur du portefeuille.
- `target_weights: pd.DataFrame` — poids cibles à chaque date de rebalancement (`0.0` si actif non détenu).
- `daily_weights: pd.DataFrame` — poids quotidiens effectifs (incluant la dérive entre rebalancements).
- `turnovers: pd.Series` — turnover constaté à chaque rebalancement (hors investissement initial).
- `risk_free_rate: float` — taux sans risque configuré.

#### Méthodes principales

- **`result.metrics() -> pd.Series`** : calcule et renvoie les indicateurs clés (base 365 jours/an) :
  - `rendement_total` : $\frac{V_{\text{fin}}}{V_{\text{début}}} - 1$
  - `rendement_annualise` : $(1 + R_{\text{total}})^{365 / N} - 1$
  - `volatilite_annualisee` : $\sigma(r_t) \times \sqrt{365}$
  - `sharpe` : $\frac{R_{\text{annualisé}} - r_f}{\sigma_{\text{annualisée}}}$
  - `max_drawdown` : $\min_t \left(\frac{V_t}{\max_{s \le t} V_s} - 1\right)$
  - `turnover_moyen` : moyenne des turnovers par rebalancement (`result.average_turnover()`).
- **`result.to_csv(folder) -> dict[str, Path]`** : crée le dossier si nécessaire et exporte 4 fichiers :
  - `track_record.csv`
  - `target_weights.csv`
  - `daily_weights.csv`
  - `metrics.csv`
- **`print(result)` (`__repr__`)** : affiche un résumé lisible des dates, de l'évolution de la valeur, du nombre de rebalancements, des métriques et des derniers poids actifs.

### 6.4. Utilisation du module `backtest`

```python
from src.backtesting_crypto_strats.backtest.backtest import run_backtest

config = {
    "start": "2026-02-01",
    "end": "2026-12-30",
    "universe": universe,
    "strategy": strat_mcap,
    "rebalancing": "monthly",
    "initial_value": 100.0,
    "risk_free_rate": 0.02,
    "source": loader,  # APILoader ou CSVLoader
}

result = run_backtest(config)

# Affichage résumé dans la console
print(result)

# Accès programmatique aux métriques et séries
metrics = result.metrics()
track = result.track_record
weights_history = result.daily_weights

# Export complet au format CSV
paths = result.to_csv("exports/top_mcap_monthly")
```

---

## 7. Modules transverses (`exceptions`, `decorators`, `utils`)

### Hiérarchie d'exceptions (`src/backtesting_crypto_strats/exceptions.py`)

Toutes les erreurs métier héritent de `BacktestingCryptoError` :

```text
BacktestingCryptoError
└── DataSourceError
    ├── APIRateLimitError       # Limite d'appels API dépassée (HTTP 429 / Binance 418, -1003)
    ├── MissingDataError        # Donnée absente, vide ou historique insuffisant
    ├── MarketCapHistoryError   # Historique de market cap demandé > 365 j ou indisponible
    └── UnknownThemeError       # Catégorie / thème inexistant chez CoinGecko
```

### Décorateurs API (`src/backtesting_crypto_strats/decorators.py`)

- `@rate_limit(calls_per_min=5)` : impose un intervalle minimal (`60 / calls_per_min` secondes) entre deux appels successifs.
- `@retry(attempts=3, backoff=20.0)` : relance automatiquement un appel API en échec avec backoff exponentiel (`backoff * 2**i`), puis lève `APIRateLimitError` (en cas de HTTP `429`) ou `DataSourceError`.

### Utilitaires temporels (`src/backtesting_crypto_strats/utils.py`)

- `_yesterday()` : date d'hier à minuit UTC (`tz-naive`).
- `_to_timestamp(dt, normalize)` : convertit une date en `pd.Timestamp` UTC sans fuseau horaire.
- `_to_ms(ts)` : convertit un `pd.Timestamp` UTC en millisecondes (format attendu par l'API Binance).
- `past_data(df, date)` : retourne les données strictement antérieures à `date` (jusqu'à `date - 1 jour` inclus) et lève `MissingDataError` si les données de la veille sont absentes.

---

## 8. Exemple complet de bout en bout

Un exemple complet de comparaison de stratégies est disponible dans `src/backtesting_crypto_strats/__main__.py`. Voici un script type illustrant l'enchaînement complet `data` -> `strategy` -> `backtest` :

```python
import logging
from pathlib import Path
import pandas as pd

from src.backtesting_crypto_strats.data.data_loaders.csv_loader import CSVLoader
from src.backtesting_crypto_strats.strategy.selection import TopMarketCap, TopMomentum
from src.backtesting_crypto_strats.strategy.weighting import (
    EqualWeighting,
    MarketCapWeighting,
    InverseVolatilityWeighting,
)
from src.backtesting_crypto_strats.strategy.contraintes import Constraints
from src.backtesting_crypto_strats.strategy.strategy import Strategy
from src.backtesting_crypto_strats.backtest.backtest import run_backtest

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

# 1. Chargement des données (remplacer CSVLoader par APILoader pour interroger les API)
loader = CSVLoader(cache_dir=Path("data_cache"))
universe = loader.get_universe()
coin_ids = universe["coin_id"].tolist()

caps = loader.get_market_caps(coin_ids)
prices = loader.get_historical_prices(
    coin_ids,
    start=caps.index.min(),
    end=caps.index.max(),
)

# 2. Définition des stratégies à comparer
constraints = Constraints(cap_weight=0.15)
strategies = {
    "TopMarketCap - MarketCapWeighted": Strategy(
        selector=TopMarketCap(n_assets=10),
        weighting=MarketCapWeighting(),
        constraints=constraints,
    ),
    "TopMomentum(30j) - EqualWeighted": Strategy(
        selector=TopMomentum(n_assets=10, lookback=30),
        weighting=EqualWeighting(),
        constraints=constraints,
    ),
    "TopMomentum(30j) - InverseVol(30j)": Strategy(
        selector=TopMomentum(n_assets=10, lookback=30),
        weighting=InverseVolatilityWeighting(lookback=30),
        constraints=constraints,
    ),
}

# 3. Exécution des backtests (en laissant 30 jours de warmup au début)
start_date = max(prices.index.min(), caps.index.min()) + pd.Timedelta(days=30)
end_date = min(prices.index.max(), caps.index.max())

for name, strategy in strategies.items():
    config = {
        "start": start_date,
        "end": end_date,
        "universe": universe,
        "strategy": strategy,
        "rebalancing": "monthly",
        "initial_value": 100.0,
        "risk_free_rate": 0.0,
        "source": loader,
    }
    result = run_backtest(config)
    print(f"\n=== {name} ===")
    print(result)
```
ent le cache local.
- **`data/data_loaders/`** : loaders haut niveau qui exposent l'interface unifiée `DataLoader` consommée par le reste du projet.
