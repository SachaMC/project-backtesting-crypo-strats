"""Source de données en direct : CoinGecko (univers, thèmes, market caps) et Binance (prix)."""
from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd
from pycoingecko import CoinGeckoAPI

from src.backtesting_crypto_strats.data.api_downloader.api_data import APIData
from src.backtesting_crypto_strats.decorators import rate_limit, retry
from src.backtesting_crypto_strats.exceptions import MarketCapHistoryError, MissingDataError, UnknownThemeError
from src.backtesting_crypto_strats.utils import _yesterday


logger = logging.getLogger(__name__)

MAX_MARKET_CAP_DAYS = 365  # limite d'historique de l'API Demo / publique CoinGecko
MAX_MARKET_CAP_GAP_DAYS = 3  # trou interne maximal comblé par forward-fill (sans look-ahead)

# Chemin vers la racine du projet et le dossier de cache
PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data_cache"


class CoinGeckoData(APIData):
    """Ne fournit que les coins dont l'historique de market cap est complet."""

    def __init__(self,
                 cache_dir : str | Path = DEFAULT_CACHE_DIR,
                 quote="USDC",
                 api_key: str | None = None) -> None:
        """Initialise la source CoinGecko, son cache CSV et sa limite d'appels par minute."""
        self._api_key = api_key or os.getenv("COINGECKO_API_KEY")
        self.calls_per_min = 30 if self._api_key else 5

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_path = self.cache_dir / "market_cache.csv"
        self._cache = self._load_cache_file()

        #if self.cache_path.exists():
        #    self._cache = pd.read_csv(self.cache_path, index_col=0, parse_dates=True)
        #else:
        #    self._cache = pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
        self.quote = quote
        self._call = rate_limit(self.calls_per_min)(self._raw_call)

        # mémoire de l'exécution en cours
        self._rejected: set[str] = set()
        self._tickers: pd.DataFrame | None = None
        self._categories: pd.DataFrame | None = None
        self._members: dict[str, pd.DataFrame] = {}

    # ---------------------------------------------------------- appel API
    @property
    def _client(self):
        """Instancie le client CoinGecko avec ou sans clé API Demo."""
        if self._api_key is None:
            self.client = CoinGeckoAPI()
        else:
            self.client = CoinGeckoAPI(demo_api_key=self._api_key)
        return self.client

    def _raw_call(self, endpoint: str, **kwargs):
        """Appelle directement une méthode du client CoinGecko sans rate limit ni retry."""
        return getattr(self._client, endpoint)(**kwargs)

    @retry(attempts=3, backoff=20.0)
    def _safe_call(self, endpoint: str, **kwargs):
        """Point de passage unique des appels CoinGecko : rate limit + retry."""
        return self._call(endpoint, **kwargs)

    # ------------------------------------------------------------ tickers
    def fetch_binance_tickers(self, max_pages: int = 50) -> pd.DataFrame:
        """Une paire (quote) par coin, sans tickers anormaux ou périmés."""
        if self._tickers is not None:
            return self._tickers

        rows = []
        for page in range(1, max_pages + 1):
            data = self._safe_call("get_exchanges_tickers_by_id", id="binance", page=page)
            tickers = data.get("tickers", [])
            for t in tickers:
                rows.append({
                    "coin_id": t.get("coin_id"),
                    "base": t.get("base"),
                    "target": t.get("target"),
                    "is_anomaly": bool(t.get("is_anomaly")),
                    "is_stale": bool(t.get("is_stale")),
                    "volume_usd": (t.get("converted_volume") or {}).get("usd"),
                })
            if len(tickers) < 100:  # dernière page
                break

        if not rows:
            raise MissingDataError("Aucun ticker Binance récupéré.")

        df = pd.DataFrame(rows)
        df = df[(df["target"] == self.quote) & ~df["is_anomaly"] & ~df["is_stale"]]
        df = df.dropna(subset=["coin_id", "base"])
        df = df.sort_values("volume_usd", ascending=False).drop_duplicates("coin_id")
        if df.empty:
            raise MissingDataError(f"Aucune paire cotée en {self.quote} sur Binance.")

        df["binance_symbol"] = df["base"] + df["target"]
        self._tickers = df[["coin_id", "base", "binance_symbol", "volume_usd"]].reset_index(drop=True)
        self._tickers.to_csv(self.cache_dir /"mapping.csv")
        return self._tickers

    # ------------------------------------------------------------- thèmes
    def get_categories(self) -> pd.DataFrame:
        """Récupère et met en cache la liste des thèmes CoinGecko (category_id, name)."""
        if self._categories is None:
            data = self._safe_call("get_coins_categories_list")
            if not data:
                raise MissingDataError("Liste des catégories vide.")
            df = pd.DataFrame(data)[["category_id", "name"]]
            self._categories = (df.drop_duplicates("category_id")
                                .sort_values("category_id").reset_index(drop=True))
        return self._categories

    def get_theme_members(self, category_id: str) -> pd.DataFrame:
        """Membres actuels d'un thème. market_cap_now ne sert pas à pondérer le passé."""
        if category_id in self._members:
            return self._members[category_id]
        if category_id not in set(self.get_categories()["category_id"]):
            raise UnknownThemeError(f"Thème inconnu : {category_id}")

        rows, page = [], 1
        while True:
            data = self._safe_call(
                "get_coins_markets", vs_currency="usd", category=category_id,
                order="market_cap_desc", per_page=250, page=page,
            )
            rows.extend(data)
            if len(data) < 250:
                break
            page += 1

        if not rows:
            raise MissingDataError(f"Thème vide : {category_id}")

        df = pd.DataFrame(rows)[["id", "symbol", "name", "market_cap", "market_cap_rank"]]
        df = df.rename(columns={"id": "coin_id", "market_cap": "market_cap_now"})
        df["symbol"] = df["symbol"].str.upper()
        df["category_id"] = category_id
        df = df.dropna(subset=["market_cap_now"])
        df = df.sort_values("market_cap_now", ascending=False).reset_index(drop=True)
        self._members[category_id] = df
        return df

    # -------------------------------------------------------- market caps
    def fetch_market_cap_history(self, coin_id: str,
                                 days: int = MAX_MARKET_CAP_DAYS) -> pd.Series:
        """Market cap quotidienne (USD), 1 appel API."""
        if days > MAX_MARKET_CAP_DAYS:
            raise MarketCapHistoryError(
                f"Historique limité à {MAX_MARKET_CAP_DAYS} jours (demandé : {days})."
            )
        data = self._safe_call(
            "get_coin_market_chart_by_id", id=coin_id, vs_currency="usd",
            days=days, interval="daily",
        )
        points = data.get("market_caps", [])
        if not points:
            raise MissingDataError(f"Pas d'historique de market cap pour {coin_id}.")

        df = pd.DataFrame(points, columns=["timestamp", "market_cap"])
        df["date"] = pd.to_datetime(df["timestamp"], unit="ms").dt.normalize()
        s = df.groupby("date")["market_cap"].last()  # un point par jour
        s = s[s > 0]
        s.name = coin_id
        return s

    def _window_start(self) -> pd.Timestamp:
        """Retourne la date de début de la fenêtre glissante de 365 jours de market cap."""
        return _yesterday() - pd.Timedelta(days=MAX_MARKET_CAP_DAYS - 2)

    def _store_market_cap(self, s: pd.Series) -> None:
        """Fusionne la série de market cap d'un actif dans market_cache.csv."""
        others = self._cache.drop(columns=s.name, errors="ignore")
        self._cache = pd.concat([others, s], axis=1).sort_index()
        self._cache.to_csv(self.cache_path, index_label="date")

    def _full_history(self, coin_id: str) -> pd.Series | None:
        """Met à jour l'historique ; l'enregistre et le renvoie seulement s'il est complet."""
        if coin_id in self._rejected:
            return None
        start, end = self._window_start(), _yesterday()
        old = self._load_cached_series(coin_id)
        full, changed = old, False

        if old is None or old.index.max() < end:
            days = MAX_MARKET_CAP_DAYS
            if old is not None:
                days = min((end - old.index.max()).days + 2, MAX_MARKET_CAP_DAYS)
            try:
                new = self.fetch_market_cap_history(coin_id, days)
            except MissingDataError as exc:
                logger.warning("%s écarté : %s", coin_id, exc)
                self._rejected.add(coin_id)
                return None
            new = new[new.index <= end]  # le jour en cours est incomplet
            full = new if old is None else pd.concat([old, new])
            full = full[~full.index.duplicated(keep="last")].sort_index()
            changed = True

        if full.empty or full.index.min() > start or full.index.max() < end:
            self._rejected.add(coin_id)
            return None

        calendar = pd.date_range(full.index.min(), end, freq="D", name="date")
        filled = full.reindex(calendar).ffill(limit=MAX_MARKET_CAP_GAP_DAYS)
        window = filled.loc[start:end]
        if window.isna().any():
            self._rejected.add(coin_id)
            return None

        if changed:
            self._store_market_cap(full)
        return window

    def get_market_caps(self, coin_ids: list[str]) -> pd.DataFrame:
        """Retourne les market caps quotidiennes des actifs disposant d'un historique complet."""
        series = []
        for i, cid in enumerate(coin_ids, 1):
            logger.info("Market cap %d/%d : %s", i, len(coin_ids), cid)
            s = self._full_history(cid)
            if s is not None:
                series.append(s)
        if not series:
            raise MissingDataError("Aucun coin avec un historique de market cap complet.")
        return pd.concat(series, axis=1).sort_index()

    # ------------------------------------------------------------ univers
    def _only_complete(self, tickers: pd.DataFrame) -> pd.DataFrame:
        """Filtre une table de tickers pour ne conserver que ceux ayant une market cap complète."""
        caps = self.get_market_caps(tickers["coin_id"].tolist())
        return tickers[tickers["coin_id"].isin(caps.columns)].reset_index(drop=True)

    def get_universe(self) -> pd.DataFrame:
        """Retourne les actifs Binance disposant d'un historique complet de market cap."""
        return self._only_complete(self.fetch_binance_tickers())

    def get_theme_universe(self, category_id: str | None = None) -> pd.DataFrame:
        """Redéfinie pour ne télécharger que les market caps des membres du thème."""
        if category_id is None:
            return self.get_universe()
        tickers = self.fetch_binance_tickers()
        members = self.get_theme_members(category_id)
        return self._only_complete(tickers[tickers["coin_id"].isin(members["coin_id"])])
