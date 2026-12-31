"""Source de données en direct : Binance (historiques de prix)."""
from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
from binance.client import Client
from binance.exceptions import BinanceAPIException

from src.backtesting_crypto_strats.data.api_downloader.api_data import APIData
from src.backtesting_crypto_strats.decorators import rate_limit, retry
from src.backtesting_crypto_strats.exceptions import APIRateLimitError, DataSourceError, MissingDataError
from src.backtesting_crypto_strats.utils import _yesterday, _to_timestamp, _to_ms


logger = logging.getLogger(__name__)

# Chemin vers la racine du projet et le dossier de cache
PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data_cache"



class BinanceData(APIData):
    """Charge et met en cache les prix de clôture historiques depuis Binance."""

    def __init__(self,
                 cache_dir: str | Path = DEFAULT_CACHE_DIR,
                 api_key: str | None = None,
                 api_secret: str | None = None,
                 calls_per_min: int = 60,
                 ) -> None:
        """Initialise la source Binance, son cache local et sa limite de requêtes."""
        self._api_key = api_key
        self._api_secret = api_secret
        self.call_per_min = calls_per_min

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_path = self.cache_dir / "historical_prices.csv"
        self.mapping_path = self.cache_dir / "mapping.csv"
        self._cache = self._load_cache_file()
        self._mapping: dict[str, str] | None = None

        self._call = rate_limit(self.call_per_min)(self._raw_call)
        self._rejected: set[str] = set()

    DEFAULT_HISTORY_DAYS = 365
    # ---------------------------------------------------------- appel API
    @property
    def _client(self) -> Client:
        """Initialise le client Binance à la première requête."""
        if self._api_key is None:
            self.client = Client()
        else:
            self.client = Client(api_key=self._api_key, api_secret=self._api_secret)
        return self.client

    # ------------------------------------------------------------ outils
    @classmethod
    def _resolve_bounds(cls, start_date: datetime | str | pd.Timestamp,
                        end_date: datetime | str | pd.Timestamp | None,
                        ) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Normalise et valide les bornes temporelles [start, end] (fin par défaut à hier)."""
        start = _to_timestamp(start_date, normalize=True)
        end = _yesterday() if end_date is None else _to_timestamp(end_date, normalize=True)
        if end < start:
            raise ValueError("end_date doit être postérieure ou égale à start_date.")
        return start, end

    @staticmethod
    def _validate_inputs(coin_ids: list[str]) -> list[str]:
        """Vérifie, nettoie en minuscules et déduplique la liste des coin_id demandés."""
        if not isinstance(coin_ids, (list, tuple)) or not coin_ids:
            raise ValueError("coin_ids doit être une liste non vide de coin_id.")
        cleaned = []
        for cid in coin_ids:
            if not isinstance(cid, str) or not cid.strip():
                raise ValueError("Chaque coin_id doit être une chaîne non vide.")
            coin_id = cid.strip().lower()
            if coin_id not in cleaned:
                cleaned.append(coin_id)
        return cleaned

    def _load_mapping(self) -> dict[str, str]:
        """Charge le mapping coin_id -> binance_symbol depuis mapping.csv."""
        if not self.mapping_path.exists():
            raise MissingDataError(f"Fichier de mapping introuvable : {self.mapping_path}")
        try:
            df = pd.read_csv(self.mapping_path)
        except (OSError, ValueError) as exc:
            raise DataSourceError(f"Lecture impossible de {self.mapping_path} : {exc}") from exc
        if "coin_id" not in df.columns or "binance_symbol" not in df.columns:
            raise DataSourceError(
                f"Colonnes 'coin_id' et 'binance_symbol' attendues dans {self.mapping_path}."
            )
        df = df.dropna(subset=["coin_id", "binance_symbol"])
        return {
            str(cid).strip().lower(): str(sym).strip().upper()
            for cid, sym in zip(df["coin_id"], df["binance_symbol"])
        }

    def _get_ticker(self, coin_id: str) -> str:
        """Retourne le ticker Binance (symbol) associé à un coin_id."""
        if self._mapping is None:
            self._mapping = self._load_mapping()
        ticker = self._mapping.get(coin_id)
        if ticker is None:
            # Recharge une fois au cas où mapping.csv aurait été mis à jour depuis l'initialisation
            self._mapping = self._load_mapping()
            ticker = self._mapping.get(coin_id)
        if ticker is None:
            raise MissingDataError(f"Aucun ticker Binance trouvé dans le mapping pour {coin_id}.")
        return ticker

    # ------------------------------------------------------------- cache
    def _store_prices(self, data: pd.Series | pd.DataFrame) -> None:
        """Met à jour historical_prices.csv sans écraser les valeurs existantes."""
        new_df = data.to_frame() if isinstance(data, pd.Series) else data.copy()
        new_df.index = pd.DatetimeIndex(new_df.index, name="date")
        if self._cache.empty:
            self._cache = new_df.sort_index()
        else:
            # combine_first conserve les valeurs déjà présentes et ne complète que les trous
            self._cache = self._cache.combine_first(new_df).sort_index()
        self._cache.index.name = "date"
        self._cache.to_csv(self.cache_path, index_label="date")

    def save_prices(self, df: pd.DataFrame) -> Path:
        """Ajoute les prix de `df` dans historical_prices.csv sans écraser l'existant."""
        if df.empty:
            raise MissingDataError("Aucun prix à sauvegarder.")
        self._store_prices(df)
        return self.cache_path

    # -------------------------------------------------------------- prix
    def fetch_price_history(
        self,
        coin_id: str,
        start_date: datetime | str | pd.Timestamp,
        end_date: datetime | str | pd.Timestamp | None = None,
    ) -> pd.Series:
        """Récupère les prix de clôture quotidiens Binance d'un coin_id (1 appel logique)."""
        coin_id = coin_id.strip().lower()
        ticker = self._get_ticker(coin_id)
        start, end = self._resolve_bounds(start_date, end_date)

        try:
            klines = self._safe_call(
                "get_historical_klines",
                symbol=ticker,
                interval=Client.KLINE_INTERVAL_1DAY,
                start_str=_to_ms(start),
                end_str=_to_ms(end),
            )
        except APIRateLimitError:
            raise
        except DataSourceError as exc:
            cause = exc.__cause__
            if isinstance(cause, BinanceAPIException):
                if cause.status_code in (418, 429) or cause.code == -1003:
                    raise APIRateLimitError(f"Limite d'appels Binance dépassée : {cause}") from cause
                if cause.code == -1121:
                    raise MissingDataError(f"Ticker Binance inconnu pour {coin_id} : {ticker}") from cause
            raise

        if not klines:
            raise MissingDataError(f"Aucun prix Binance pour {coin_id} ({ticker}).")

        dates = pd.to_datetime([k[0] for k in klines], unit="ms").normalize()
        closes = [float(k[4]) for k in klines]
        s = pd.Series(closes, index=pd.DatetimeIndex(dates, name="date"), name=coin_id)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        s = s[s.index <= _yesterday()]  # le jour en cours est incomplet
        if s.empty:
            raise MissingDataError(f"Aucun prix clôturé Binance pour {coin_id} ({ticker}).")
        return s

    @staticmethod
    def _missing_ranges(old: pd.Series | None, start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        """Intervalles [début, fin] absents du cache pour un actif."""
        if old is None:
            return [(start, end)]
        ranges = []
        if start < old.index.min():
            ranges.append((start, old.index.min()))
        if end > old.index.max():
            ranges.append((old.index.max(), end))
        return ranges

    def _update_coin(self, coin_id: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series | None:
        """Complète en mémoire les plages de prix manquantes d'un actif sur [start, end]."""
        if coin_id in self._rejected:
            return None
        old = self._load_cached_series(coin_id)
        full = old

        for r_start, r_end in self._missing_ranges(old, start, end):
            try:
                new = self.fetch_price_history(coin_id, r_start, r_end)
            except MissingDataError as exc:
                logger.warning("%s écarté : %s", coin_id, exc)
                if full is None:
                    self._rejected.add(coin_id)
                    return None
                continue
            full = new if full is None else full.combine_first(new)

        if full is None or full.empty:
            return None
        full = full.sort_index()
        sliced = full.loc[start:end]
        return sliced if not sliced.empty else None

    def get_historical_prices(self,
                              coin_ids: list[str],
                              start_date: datetime | str | pd.Timestamp,
                              end_date: datetime | str | pd.Timestamp | None = None,
                              ) -> pd.DataFrame:
        """Retourne les prix de clôture quotidiens (index = date, colonnes = coin_id) sans écrire sur le disque."""
        coin_ids = self._validate_inputs(coin_ids)
        start, end = self._resolve_bounds(start_date, end_date)

        series = []
        for i, coin_id in enumerate(coin_ids, 1):
            logger.info("Prix %d/%d : %s", i, len(coin_ids), coin_id)
            s = self._update_coin(coin_id, start, end)
            if s is not None:
                series.append(s)

        if not series:
            raise MissingDataError("Aucun historique de prix récupéré.")
        return pd.concat(series, axis=1).sort_index()