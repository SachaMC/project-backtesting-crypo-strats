"""
Récupération des données CoinGecko demandées par le sujet, retraitement
et sauvegarde en CSV :

  1. Actifs cotés sur Binance + correspondance id CoinGecko <-> paire Binance
       /exchanges/binance/tickers   (paginé, 100 tickers par page)
  2. Liste des thèmes (catégories)
       /coins/categories/list
  3. Membres d'un thème + market cap ACTUELLE
       /coins/markets?category=...
  4. Historique de market cap (365 derniers jours maximum PAR APPEL)
       /coins/{id}/market_chart

Historique de market cap : mise à jour INCRÉMENTALE
  - un CSV par coin dans data_cache/market_caps/<coin_id>.csv
  - au lancement, on lit la dernière date déjà stockée :
        * à jour (hier présent)  -> aucun appel API
        * en retard de k jours   -> appel sur k+2 jours seulement, fusionné
        * absent                 -> appel sur 365 jours
  - l'ancien historique n'est jamais supprimé : en relançant régulièrement,
    l'historique stocké dépasse peu à peu les 365 jours de l'API
  - le jour en cours est écarté (donnée incomplète)

Contraintes gérées explicitement :
  - limite d'appels par minute   -> décorateur @rate_limit
  - erreurs réseau / 429         -> décorateur @retry puis exception du package
  - market cap > 365 jours       -> MarketCapHistoryError (pas de repli sur la
                                    market cap actuelle : biais d'anticipation)

Dans le package final, déplacer :
  - les exceptions     -> cryptobt/exceptions.py
  - les décorateurs    -> cryptobt/decorators.py
"""
from __future__ import annotations

import functools
import logging
import os
import time
from pathlib import Path

import pandas as pd
from pycoingecko import CoinGeckoAPI

logger = logging.getLogger(__name__)

MAX_MARKET_CAP_DAYS = 365


# ======================================================================
# Exceptions propres au package
# ======================================================================
class CryptoBTError(Exception):
    """Exception de base du package."""


class DataSourceError(CryptoBTError):
    """Erreur générique de récupération de données."""


class APIRateLimitError(DataSourceError):
    """Limite d'appels de l'API dépassée (HTTP 429)."""


class MissingDataError(DataSourceError):
    """Donnée absente ou vide."""


class MarketCapHistoryError(DataSourceError):
    """Historique de market cap demandé au-delà de 365 jours."""


class UnknownThemeError(DataSourceError):
    """Le thème demandé n'existe pas chez CoinGecko."""


# ======================================================================
# Décorateurs
# ======================================================================
def rate_limit(calls_per_min: int = 5):
    """Garantit un intervalle minimal entre deux appels de la fonction décorée."""
    interval = 60.0 / calls_per_min
    state = {"last": 0.0}

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            wait = interval - (time.monotonic() - state["last"])
            if wait > 0:
                time.sleep(wait)
            try:
                return func(*args, **kwargs)
            finally:
                state["last"] = time.monotonic()

        return wrapper

    return decorator


def retry(attempts: int = 3, backoff: float = 20.0):
    """Relance la fonction avec attente croissante, puis lève une exception du package."""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exc = None
            for i in range(attempts):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:  # erreurs requests / pycoingecko
                    last_exc = exc
                    logger.warning("Tentative %d/%d échouée : %s", i + 1, attempts, exc)
                    if i < attempts - 1:
                        time.sleep(backoff * (2 ** i))
            if "429" in str(last_exc):
                raise APIRateLimitError(f"Limite CoinGecko dépassée : {last_exc}") from last_exc
            raise DataSourceError(f"Échec de l'appel CoinGecko : {last_exc}") from last_exc

        return wrapper

    return decorator


# ======================================================================
# Source CoinGecko
# ======================================================================
class CoinGeckoData:
    """Récupère, nettoie et enregistre en CSV les données CoinGecko."""

    def __init__(self, cache_dir="data_cache", quote="USDT", api_key: str | None = None):
        api_key = api_key or os.getenv("COINGECKO_API_KEY")

        if api_key:
            self._client = CoinGeckoAPI(demo_api_key=api_key)
            calls_per_min = 30      # marge de sécurité sous les 100
        else:
            self._client = CoinGeckoAPI()   # API publique sans clé
            calls_per_min = 5

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.caps_dir = self.cache_dir / "market_caps"
        self.caps_dir.mkdir(exist_ok=True)
        self.quote = quote
        self._call = rate_limit(calls_per_min)(self._raw_call)

    # ---------------------------------------------------------- appel API
    def _raw_call(self, endpoint: str, **kwargs):
        return getattr(self._client, endpoint)(**kwargs)

    @retry(attempts=3, backoff=20.0)
    def _safe_call(self, endpoint: str, **kwargs):
        """Point de passage unique de tous les appels : rate limit + retry."""
        return self._call(endpoint, **kwargs)

    # ------------------------------------------------ 1. Tickers Binance
    def fetch_binance_tickers(self, max_pages: int = 50) -> pd.DataFrame:
        """
        Actifs cotés sur Binance avec correspondance id CoinGecko <-> paire Binance.
        Retraitement : une seule paire (quote) par coin, tickers anormaux ou
        périmés écartés, tri par volume décroissant.
        """
        rows = []
        for page in range(1, max_pages + 1):
            data = self._safe_call("get_exchanges_tickers_by_id", id="binance", page=page)
            tickers = data.get("tickers", [])
            if not tickers:
                break
            for t in tickers:
                rows.append({
                    "coin_id": t.get("coin_id"),
                    "base": t.get("base"),
                    "target": t.get("target"),
                    "is_anomaly": t.get("is_anomaly"),
                    "is_stale": t.get("is_stale"),
                    "volume_usd": (t.get("converted_volume") or {}).get("usd"),
                })
            logger.info("Page %d : %d tickers", page, len(tickers))
            if len(tickers) < 100:  # dernière page
                break

        if not rows:
            raise MissingDataError("Aucun ticker Binance récupéré.")

        df = pd.DataFrame(rows)
        df["is_anomaly"] = df["is_anomaly"].fillna(False).astype(bool)
        df["is_stale"] = df["is_stale"].fillna(False).astype(bool)
        df = df[(df["target"] == self.quote) & ~df["is_anomaly"] & ~df["is_stale"]]
        df = df.dropna(subset=["coin_id", "base"])
        df = df.sort_values("volume_usd", ascending=False).drop_duplicates("coin_id")
        df["binance_symbol"] = df["base"] + df["target"]  # ex : BTCUSDT
        df = df[["coin_id", "base", "binance_symbol", "volume_usd"]].reset_index(drop=True)

        if df.empty:
            raise MissingDataError(f"Aucune paire cotée en {self.quote} sur Binance.")
        return df

    # ------------------------------------------------------ 2. Thèmes
    def fetch_categories(self) -> pd.DataFrame:
        """Liste des thèmes : colonnes category_id et name."""
        data = self._safe_call("get_coins_categories_list")
        if not data:
            raise MissingDataError("Liste des catégories vide.")
        df = pd.DataFrame(data)[["category_id", "name"]]
        return df.drop_duplicates("category_id").sort_values("category_id").reset_index(drop=True)

    # ------------------------------------------------ 3. Membres d'un thème
    def fetch_theme_members(self, category_id: str,
                            valid_categories: pd.DataFrame | None = None) -> pd.DataFrame:
        """
        Membres d'un thème avec market cap ACTUELLE (classement du jour).
        Cette market cap ne doit servir qu'à définir l'appartenance au thème,
        jamais à pondérer un indice à une date passée.
        """
        if valid_categories is not None and category_id not in set(valid_categories["category_id"]):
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
            raise MissingDataError(f"Thème vide ou inconnu : {category_id}")

        df = pd.DataFrame(rows)[["id", "symbol", "name", "market_cap", "market_cap_rank"]]
        df = df.rename(columns={"id": "coin_id", "market_cap": "market_cap_now"})
        df["symbol"] = df["symbol"].str.upper()
        df["category_id"] = category_id
        df = df.dropna(subset=["market_cap_now"])
        return df.sort_values("market_cap_now", ascending=False).reset_index(drop=True)

    # ------------------------------------------ 4. Historique de market cap
    def fetch_market_cap_history(self, coin_id: str, days: int = MAX_MARKET_CAP_DAYS) -> pd.Series:
        """Market cap quotidienne (USD) sur `days` jours, 365 maximum (1 appel API)."""
        if days > MAX_MARKET_CAP_DAYS:
            raise MarketCapHistoryError(
                f"Historique limité à {MAX_MARKET_CAP_DAYS} jours (demandé : {days}). "
                "Utiliser la market cap actuelle pour une date passée est interdit "
                "(biais d'anticipation)."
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
        # CoinGecko ajoute parfois un point du jour en doublon : on garde le dernier
        s = df.groupby("date")["market_cap"].last()
        s = s[s > 0].dropna()
        s.name = coin_id
        return s

    # ---------------------- 4b. Mise à jour incrémentale de l'historique
    @staticmethod
    def _yesterday() -> pd.Timestamp:
        today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
        return today - pd.Timedelta(days=1)

    def _cache_path(self, coin_id: str) -> Path:
        return self.caps_dir / f"{coin_id}.csv"

    def load_cached_market_cap(self, coin_id: str) -> pd.Series | None:
        """Historique déjà stocké pour ce coin, ou None."""
        path = self._cache_path(coin_id)
        if not path.exists():
            return None
        s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0].dropna()
        s.name = coin_id
        return s if not s.empty else None

    def update_market_cap_history(self, coin_id: str) -> tuple[pd.Series, str]:
        """
        Met à jour le CSV d'un coin en ne demandant que les jours manquants.
        Renvoie (série complète, statut).
        """
        yesterday = self._yesterday()
        old = self.load_cached_market_cap(coin_id)

        if old is None:
            days, gap = MAX_MARKET_CAP_DAYS, None
        else:
            gap = (yesterday - old.index.max()).days
            if gap <= 0:
                return old, "à jour"
            days = min(gap + 2, MAX_MARKET_CAP_DAYS)  # +2 : marge de recouvrement

        new = self.fetch_market_cap_history(coin_id, days)
        new = new[new.index <= yesterday]  # jour en cours = donnée incomplète
        if new.empty:
            raise MissingDataError(f"Aucune donnée complète pour {coin_id}.")

        if old is None:
            full, status = new, f"nouveau ({len(new)} jours)"
        else:
            if gap > MAX_MARKET_CAP_DAYS:
                logger.warning(
                    "%s : trou de %d jours dans l'historique (> %d, non récupérable).",
                    coin_id, gap - MAX_MARKET_CAP_DAYS, MAX_MARKET_CAP_DAYS,
                )
            full = pd.concat([old, new])
            full = full[~full.index.duplicated(keep="last")].sort_index()  # la donnée récente prime
            status = f"mis à jour (+{len(full) - len(old)} jours)"

        full.to_csv(self._cache_path(coin_id), header=True)
        return full, status

    def update_all_market_caps(self, coin_ids: list[str],
                               retry_missing: bool = False) -> pd.DataFrame:
        """
        Met à jour l'historique de tous les coins demandés, puis construit le
        tableau large (index = date, colonnes = coin_id) avec TOUT l'historique
        stocké.

        - coins à jour : aucun appel API
        - coins sans donnée chez CoinGecko : notés dans market_caps_missing.csv
          et ignorés aux lancements suivants (sauf retry_missing=True)
        - limite d'API atteinte : arrêt propre, relancer plus tard reprend
          là où on s'est arrêté
        """
        missing_path = self.cache_dir / "market_caps_missing.csv"
        missing = {}
        if missing_path.exists():
            missing = dict(pd.read_csv(missing_path)[["coin_id", "reason"]].values)

        stats = {"à jour": 0, "mis à jour": 0, "nouveau": 0, "ignoré": 0, "échec": 0}
        total = len(coin_ids)

        for i, cid in enumerate(coin_ids, 1):
            if cid in missing and not retry_missing:
                stats["ignoré"] += 1
                continue
            try:
                _, status = self.update_market_cap_history(cid)
            except APIRateLimitError as exc:
                logger.error("Limite d'API atteinte, arrêt (relancer plus tard) : %s", exc)
                break
            except MissingDataError as exc:
                missing[cid] = str(exc)
                stats["ignoré"] += 1
                logger.warning("[%d/%d] %s : pas de donnée (%s)", i, total, cid, exc)
                continue
            except DataSourceError as exc:
                stats["échec"] += 1
                logger.warning("[%d/%d] %s : échec (%s)", i, total, cid, exc)
                continue

            stats[status.split(" ")[0] if status != "à jour" else "à jour"] += 1
            logger.info("[%d/%d] %s : %s", i, total, cid, status)

        if missing:
            pd.DataFrame(sorted(missing.items()), columns=["coin_id", "reason"]).to_csv(
                missing_path, index=False)
        logger.info("Bilan : %s", stats)

        return self.build_market_cap_table(coin_ids)

    def build_market_cap_table(self, coin_ids: list[str]) -> pd.DataFrame:
        """Assemble les CSV par coin en un tableau large (tout l'historique stocké)."""
        series = [s for s in (self.load_cached_market_cap(c) for c in coin_ids) if s is not None]
        if not series:
            raise MissingDataError("Aucun historique de market cap disponible.")
        return pd.concat(series, axis=1).sort_index()

    # --------------------------------------------------------- 5. CSV
    def save_csv(self, df: pd.DataFrame, name: str, index: bool = False) -> Path:
        path = self.cache_dir / f"{name}.csv"
        df.to_csv(path, index=index)
        logger.info("Sauvegardé : %s (%d lignes)", path, len(df))
        return path

    # ------------------------------------------------------- pipeline
    def fetch_and_save_all(self, theme: str | None = None,
                           top_n: int | None = None) -> dict[str, Path]:
        """
        Pipeline complet : récupère, retraite et enregistre en CSV.
        - theme=None      : univers = tous les coins cotés sur Binance
        - theme="layer-1" : univers = membres du thème cotés sur Binance
        - top_n=None      : tous les coins de l'univers (sinon les top_n premiers)
        """
        paths = {}

        tickers = self.fetch_binance_tickers()
        paths["binance_tickers"] = self.save_csv(tickers, "binance_tickers")

        categories = self.fetch_categories()
        paths["categories"] = self.save_csv(categories, "categories")

        if theme:
            members = self.fetch_theme_members(theme, valid_categories=categories)
            paths["theme_members"] = self.save_csv(members, f"theme_members_{theme}")
            members = members[members["coin_id"].isin(tickers["coin_id"])]
            coin_ids = members["coin_id"].tolist()
        else:
            coin_ids = tickers["coin_id"].tolist()

        if top_n:
            coin_ids = coin_ids[:top_n]
        if not coin_ids:
            raise MissingDataError("Univers vide après croisement avec Binance.")

        caps = self.update_all_market_caps(coin_ids)
        paths["market_caps"] = self.save_csv(caps, "market_caps", index=True)
        return paths


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    source = CoinGeckoData()
    print(source._client.ping())
    # Tous les coins cotés sur Binance (USDT). Pour un thème : theme="layer-1"
    result = source.fetch_and_save_all(theme=None, top_n=None)
    for key, p in result.items():
        print(key, "->", p)