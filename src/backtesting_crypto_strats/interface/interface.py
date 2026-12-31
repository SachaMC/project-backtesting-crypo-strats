"""Interface Streamlit pour le moteur de backtesting crypto long-only."""
from __future__ import annotations

import math
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data_cache"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtesting_crypto_strats.backtest.backtest import FREQUENCIES, run_backtest
from src.backtesting_crypto_strats.backtest.result import BacktestResult
from src.backtesting_crypto_strats.data.data_loaders.api_loader import APILoader
from src.backtesting_crypto_strats.data.data_loaders.csv_loader import CSVLoader
from src.backtesting_crypto_strats.data.data_loaders.data_loader import DataLoader
from src.backtesting_crypto_strats.exceptions import BacktestingCryptoError, MissingDataError
from src.backtesting_crypto_strats.strategy.constraints import Constraints
from src.backtesting_crypto_strats.strategy.selection import (
    LowVolatilitySelector,
    Selector,
    TopMarketCap,
    TopMomentum,
)
from src.backtesting_crypto_strats.strategy.strategy import Strategy
from src.backtesting_crypto_strats.strategy.weighting import (
    EqualWeighting,
    InverseVolatilityWeighting,
    MarketCapWeighting,
    Weighting,
)
from src.backtesting_crypto_strats.utils import _yesterday

SELECTOR_DESCRIPTIONS: dict[str, str] = {
    "TopMarketCap": "Sélectionne les N actifs aux plus fortes capitalisations boursières à J-1.",
    "TopMomentum": "Sélectionne les N actifs ayant le meilleur rendement cumulé sur la fenêtre lookback.",
    "LowVolatilitySelector": "Sélectionne les N actifs ayant la plus faible volatilité sur la fenêtre lookback.",
}

WEIGHTING_DESCRIPTIONS: dict[str, str] = {
    "EqualWeighting": "Équipondération : chaque actif sélectionné reçoit le même poids (1 / N).",
    "MarketCapWeighting": "Pondération proportionnelle à la market cap de chaque actif à J-1.",
    "InverseVolatilityWeighting": "Pondération inversement proportionnelle à la volatilité des rendements sur la fenêtre lookback.",
}

REBALANCING_LABELS: dict[str, str] = {
    "daily": "Quotidien (daily)",
    "weekly": "Hebdomadaire (weekly)",
    "monthly": "Mensuel (monthly)",
    "quarterly": "Trimestriel (quarterly)",
}


def _init_session_state() -> None:
    """Initialise les clés de session Streamlit."""
    defaults = {
        "loader": None,
        "source_type": None,
        "cache_dir": str(DEFAULT_CACHE_DIR),
        "categories": None,
        "universe": None,
        "universe_label": None,
        "date_bounds": None,
        "strategy": None,
        "strategy_summary": None,
        "backtest_result": None,
        "backtest_context": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_downstream_state(*, reset_categories: bool = False, reset_universe: bool = True) -> None:
    """Réinitialise les états dépendants lors d'un changement de source ou d'univers."""
    if reset_categories:
        st.session_state["categories"] = None
    if reset_universe:
        st.session_state["universe"] = None
        st.session_state["universe_label"] = None
        st.session_state["date_bounds"] = None
    st.session_state["backtest_result"] = None
    st.session_state["backtest_context"] = None


def _required_history_days(strategy: Strategy) -> int:
    """Retourne le nombre de jours de warmup requis par la stratégie."""
    return max(
        getattr(strategy.selector, "lookback", 1),
        getattr(strategy.weighting, "lookback", 1),
        1,
    )


def _detect_csv_date_bounds(loader: DataLoader, universe: pd.DataFrame) -> tuple[date, date] | None:
    """Détermine la plage de dates commune disponible pour un CSVLoader."""
    if not isinstance(loader, CSVLoader) or universe.empty:
        return None
    try:
        coin_ids = universe["coin_id"].tolist()
        caps = loader.get_market_caps(coin_ids)
        prices = loader.get_historical_prices(
            coin_ids,
            start=caps.index.min(),
            end=caps.index.max(),
        )
        start_ts = max(prices.index.min(), caps.index.min())
        end_ts = min(prices.index.max(), caps.index.max())
        if start_ts < end_ts:
            return start_ts.date(), end_ts.date()
    except Exception:
        return None
    return None


def _build_manual_theme_universe(
    loader: DataLoader,
    category_ids: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Construit l'univers agrégé pour une liste de thèmes sélectionnés manuellement."""
    frames: list[pd.DataFrame] = []
    warnings: list[str] = []

    for cat_id in category_ids:
        try:
            df = loader.get_theme_universe(cat_id)
            if df.empty:
                warnings.append(f"Thème '{cat_id}' : aucun actif trouvé dans l'univers Binance.")
            else:
                frames.append(df)
        except BacktestingCryptoError as exc:
            warnings.append(f"Thème '{cat_id}' ignoré : {exc}")

    if not frames:
        raise MissingDataError(
            "Aucun actif investissable n'a pu être chargé pour les thèmes sélectionnés."
        )

    universe = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["coin_id"])
    if "volume_usd" in universe.columns:
        universe = universe.sort_values("volume_usd", ascending=False)
    return universe.reset_index(drop=True), warnings


def _build_strategy(
    selector_name: str,
    n_assets: int,
    selector_lookback: int,
    weighting_name: str,
    weighting_lookback: int,
    use_cap: bool,
    cap_weight: float | None,
) -> tuple[Strategy, str]:
    """Instancie la stratégie et génère son libellé descriptif."""
    selector: Selector
    if selector_name == "TopMarketCap":
        selector = TopMarketCap(n_assets=n_assets)
        sel_desc = f"TopMarketCap(n={n_assets})"
    elif selector_name == "TopMomentum":
        selector = TopMomentum(n_assets=n_assets, lookback=selector_lookback)
        sel_desc = f"TopMomentum(n={n_assets}, lookback={selector_lookback}j)"
    elif selector_name == "LowVolatilitySelector":
        selector = LowVolatilitySelector(n_assets=n_assets, lookback=selector_lookback)
        sel_desc = f"LowVolatilitySelector(n={n_assets}, lookback={selector_lookback}j)"
    else:
        raise ValueError(f"Sélecteur inconnu : {selector_name}")

    weighting: Weighting
    if weighting_name == "EqualWeighting":
        weighting = EqualWeighting()
        wgt_desc = "EqualWeighting"
    elif weighting_name == "MarketCapWeighting":
        weighting = MarketCapWeighting()
        wgt_desc = "MarketCapWeighting"
    elif weighting_name == "InverseVolatilityWeighting":
        weighting = InverseVolatilityWeighting(lookback=weighting_lookback)
        wgt_desc = f"InverseVolatilityWeighting(lookback={weighting_lookback}j)"
    else:
        raise ValueError(f"Pondération inconnue : {weighting_name}")

    effective_cap = cap_weight if use_cap else None
    constraints = Constraints(cap_weight=effective_cap)
    cap_desc = f"Cap {effective_cap:.0%}" if effective_cap is not None else "Sans cap"

    strategy = Strategy(selector=selector, weighting=weighting, constraints=constraints)
    summary = f"{sel_desc} | {wgt_desc} | {cap_desc}"
    return strategy, summary


def _render_sidebar_summary() -> None:
    """Affiche dans la barre latérale le récapitulatif de la configuration courante."""
    with st.sidebar:
        st.header("Configuration active")

        source_type = st.session_state.get("source_type")
        if source_type:
            st.success(f"**Source :** {source_type}")
            st.caption(f"Dossier cache : `{st.session_state.get('cache_dir')}`")
        else:
            st.warning("**Source :** non initialisée")

        universe = st.session_state.get("universe")
        if isinstance(universe, pd.DataFrame) and not universe.empty:
            st.success(
                f"**Univers :** {len(universe)} actifs\n\n"
                f"{st.session_state.get('universe_label', '')}"
            )
        else:
            st.warning("**Univers :** non chargé")

        strategy_summary = st.session_state.get("strategy_summary")
        if strategy_summary:
            st.info(f"**Stratégie :**\n\n{strategy_summary}")


def _csv_last_update(cache_path: Path, filenames: list[str]) -> datetime | None:
    """Retourne la date de dernière mise à jour des fichiers CSV du cache (la plus ancienne parmi ceux présents)."""
    mtimes = [
        (cache_path / name).stat().st_mtime
        for name in filenames
        if (cache_path / name).exists()
    ]
    if not mtimes:
        return None
    return datetime.fromtimestamp(min(mtimes))


def _render_source_tab() -> None:
    """Onglet 1 : Source Selection (CSV ou API + paramétrage de cache_dir)."""
    st.subheader("Sélection de la source de données")

    source_choice = st.radio(
        "Type de source",
        options=["CSV", "API"],
        horizontal=True,
        key="source_choice_widget",
        help="CSV relit les fichiers locaux dans cache_dir (rapide, hors-ligne). API interroge CoinGecko et Binance en direct.",
    )

    if source_choice == "API":
        st.warning(
            "⚠️ **Attention : le chargement via API peut prendre entre 10 et 20 minutes** "
            "(en raison des limites de requêtes des API CoinGecko et Binance). "
            "Privilégiez la source **CSV** si vous disposez déjà d'un cache local à jour."
        )
    else:
        st.info(
            "La source **CSV** charge les données localement depuis `cache_dir` sans aucun appel réseau."
        )

    cache_dir_input = st.text_input(
        "Dossier de cache (`cache_dir`)",
        value=st.session_state.get("cache_dir", str(DEFAULT_CACHE_DIR)),
        key="cache_dir_widget",
        help="Chemin vers le dossier contenant (ou destiné à recevoir) les fichiers CSV du projet.",
    )
    cache_path = Path(cache_dir_input).expanduser()

    if cache_path.is_dir():
        expected_files = [
            "universe.csv",
            "categories.csv",
            "market_caps.csv",
            "historical_prices.csv",
        ]
        present = [f for f in expected_files if (cache_path / f).exists()]
        missing = [f for f in expected_files if not (cache_path / f).exists()]
        if source_choice == "CSV":
            if not missing:
                st.caption(f"Dossier trouvé. Fichiers CSV détectés : {', '.join(present)}.")
            else:
                st.caption(
                    f"Dossier trouvé. Présents : {', '.join(present) or 'aucun'} | "
                    f"Manquants : {', '.join(missing)}."
                )

            last_update = _csv_last_update(cache_path, expected_files)
            today = date.today()
            if last_update is not None and not missing and last_update.date() == today:
                st.success(
                    f"Dernière mise à jour des CSV : **{last_update.strftime('%Y-%m-%d %H:%M')}** "
                    "(à jour aujourd'hui)."
                )
            else:
                if last_update is None:
                    st.warning(
                        "Aucun fichier CSV principal trouvé dans `cache_dir`. "
                        "Vous pouvez générer le cache local via `update_csv` (durée estimée : 10 à 20 minutes)."
                    )
                else:
                    st.warning(
                        f"Dernière mise à jour des CSV : **{last_update.strftime('%Y-%m-%d %H:%M')}** "
                        f"(antérieure à aujourd'hui, {today}). "
                        "Vous pouvez mettre à jour les fichiers via `update_csv` (durée estimée : 10 à 20 minutes)."
                    )

                if st.button(
                    "Mettre à jour les CSV maintenant (`update_csv`)",
                    key="btn_csv_update_from_source",
                ):
                    with st.spinner("Mise à jour des fichiers CSV via API en cours (10 à 20 minutes)..."):
                        try:
                            api_updater = APILoader(cache_dir=cache_path)
                            exported = api_updater.update_csv()
                            _reset_downstream_state(reset_categories=True, reset_universe=True)
                            st.success(
                                "Mise à jour CSV terminée : "
                                + ", ".join(
                                    f"{name} (`{path.name}`)" for name, path in exported.items()
                                )
                            )
                            st.rerun()
                        except (BacktestingCryptoError, ValueError, OSError) as exc:
                            st.error(f"Échec de la mise à jour CSV : {exc}")
        else:
            st.caption(f"Dossier `cache_dir` existant : `{cache_path}`")
    else:
        st.caption(f"Le dossier `{cache_path}` n'existe pas encore.")

    quote = "USDC"
    coingecko_api_key: str | None = None
    binance_api_key: str | None = None
    binance_api_secret: str | None = None
    binance_calls_per_min = 60
    create_dir_if_missing = True

    if source_choice == "API":
        with st.expander("Paramètres API avancés (optionnels)", expanded=False):
            col1, col2 = st.columns(2)
            with col1:
                quote = st.text_input("Devise de cotation (quote)", value="USDC", key="api_quote")
                coingecko_api_key = (
                    st.text_input(
                        "Clé API CoinGecko (optionnel)",
                        value="",
                        type="password",
                        key="api_cg_key",
                        help="Laisser vide pour utiliser la variable d'environnement COINGECKO_API_KEY ou l'API publique.",
                    ).strip()
                    or None
                )
            with col2:
                binance_calls_per_min = int(
                    st.number_input(
                        "Appels Binance / min",
                        min_value=1,
                        max_value=1200,
                        value=60,
                        step=10,
                        key="api_bn_cpm",
                    )
                )
                binance_api_key = (
                    st.text_input(
                        "Clé API Binance (optionnel)",
                        value="",
                        type="password",
                        key="api_bn_key",
                    ).strip()
                    or None
                )
                binance_api_secret = (
                    st.text_input(
                        "Secret API Binance (optionnel)",
                        value="",
                        type="password",
                        key="api_bn_secret",
                    ).strip()
                    or None
                )
            create_dir_if_missing = st.checkbox(
                "Créer automatiquement `cache_dir` s'il n'existe pas",
                value=True,
                key="api_create_cache_dir",
            )

    if st.button("Valider la source de données", type="primary", key="btn_validate_source"):
        if not cache_dir_input.strip():
            st.error("Veuillez renseigner un chemin valide pour `cache_dir`.")
        else:
            try:
                if source_choice == "CSV":
                    loader: DataLoader = CSVLoader(cache_dir=cache_path)
                else:
                    if create_dir_if_missing:
                        cache_path.mkdir(parents=True, exist_ok=True)
                    loader = APILoader(
                        cache_dir=cache_path,
                        quote=quote.strip().upper() or "USDC",
                        coingecko_api_key=coingecko_api_key,
                        binance_api_key=binance_api_key,
                        binance_api_secret=binance_api_secret,
                        binance_calls_per_min=binance_calls_per_min,
                    )

                st.session_state["loader"] = loader
                st.session_state["source_type"] = source_choice
                st.session_state["cache_dir"] = str(cache_path)
                _reset_downstream_state(reset_categories=True, reset_universe=True)
                st.success(f"Source **{source_choice}** initialisée avec `cache_dir = {cache_path}`.")
            except (BacktestingCryptoError, ValueError, OSError) as exc:
                st.error(f"Impossible d'initialiser la source {source_choice} : {exc}")

    # Option de rafraîchissement CSV lorsque la source active est API
    active_loader = st.session_state.get("loader")
    if isinstance(active_loader, APILoader):
        st.divider()
        st.markdown("#### Export du cache CSV depuis l'API (optionnel)")
        st.caption(
            "Permet de télécharger l'ensemble des données et de les enregistrer en CSV dans "
            "`cache_dir` pour pouvoir ensuite utiliser la source CSV hors-ligne (durée estimée : 10 à 20 min)."
        )
        if st.button("Mettre à jour les fichiers CSV (`update_csv`)", key="btn_update_csv"):
            with st.spinner("Téléchargement et export CSV en cours (10 à 20 minutes)..."):
                try:
                    exported = active_loader.update_csv()
                    st.success(
                        "Export CSV terminé : "
                        + ", ".join(f"{name} (`{path.name}`)" for name, path in exported.items())
                    )
                except (BacktestingCryptoError, ValueError, OSError) as exc:
                    st.error(f"Échec de la mise à jour CSV : {exc}")


def _render_universe_tab() -> None:
    """Onglet 2 : Universe / Theme Selection (all themes ou sélection manuelle)."""
    st.subheader("Sélection de l'univers et des thèmes")

    loader: DataLoader | None = st.session_state.get("loader")
    source_type: str | None = st.session_state.get("source_type")

    if loader is None:
        st.info(
            "Veuillez d'abord configurer et valider une source de données dans l'onglet "
            "**1. Source Selection**."
        )
        return

    selection_mode = st.radio(
        "Mode de sélection de l'univers",
        options=["All themes", "Sélection manuelle des thèmes"],
        horizontal=True,
        key="universe_mode_widget",
    )

    selected_category_ids: list[str] = []
    category_id_to_name: dict[str, str] = {}

    if selection_mode == "Sélection manuelle des thèmes":
        if st.session_state.get("categories") is None:
            with st.spinner("Chargement de la liste des thèmes..."):
                try:
                    st.session_state["categories"] = loader.get_categories()
                except (BacktestingCryptoError, ValueError, OSError) as exc:
                    st.error(f"Impossible de récupérer la liste des thèmes : {exc}")
                    return

        categories_df: pd.DataFrame = st.session_state["categories"]
        available_local_themes: set[str] | None = None

        if isinstance(loader, CSVLoader):
            available_local_themes = {
                p.stem.removeprefix("theme_members_")
                for p in loader.cache_dir.glob("theme_members_*.csv")
            }
            if available_local_themes:
                only_local = st.checkbox(
                    f"Afficher uniquement les thèmes présents localement ({len(available_local_themes)})",
                    value=False,
                    key="only_local_themes_widget",
                )
                if only_local:
                    categories_df = categories_df[
                        categories_df["category_id"].isin(available_local_themes)
                    ].reset_index(drop=True)
            else:
                st.info(
                    f"Aucun fichier `theme_members_<category_id>.csv` n'est encore présent dans "
                    f"`{loader.cache_dir}`. Sélectionnez un ou plusieurs thèmes ci-dessous puis "
                    "cliquez sur **Télécharger les thèmes sélectionnés en CSV** (~2 à 12 s/thème)."
                )

        if categories_df.empty:
            st.warning("Aucun thème disponible à afficher.")
        else:
            category_id_to_name = dict(
                zip(categories_df["category_id"].astype(str), categories_df["name"].astype(str))
            )
            options = categories_df["category_id"].astype(str).tolist()

            def _format_theme(cat_id: str) -> str:
                name = category_id_to_name.get(cat_id, cat_id)
                if available_local_themes is not None and cat_id in available_local_themes:
                    return f"{name} ({cat_id}) [CSV disponible]"
                return f"{name} ({cat_id})"

            selected_category_ids = st.multiselect(
                "Sélectionnez un ou plusieurs thèmes à inclure dans l'univers",
                options=options,
                format_func=_format_theme,
                key="manual_themes_multiselect",
                placeholder="Rechercher et sélectionner des thèmes...",
            )

            # Export rapide en CSV des thèmes sélectionnés (via APILoader.update_themes_csv)
            if selected_category_ids:
                if isinstance(loader, CSVLoader):
                    missing_local = [
                        cid for cid in selected_category_ids if cid not in (available_local_themes or set())
                    ]
                    if missing_local:
                        st.warning(
                            f"{len(missing_local)} thème(s) sélectionné(s) absent(s) du cache local : "
                            f"`{', '.join(missing_local)}`. "
                            "Téléchargez-les en CSV pour pouvoir les utiliser en mode CSV (~2 s/thème avec clé API, ~12 s sans clé)."
                        )
                        if st.button(
                            f"Télécharger {len(missing_local)} thème(s) en CSV (`update_themes_csv`)",
                            key="btn_download_missing_themes_csv",
                        ):
                            with st.spinner(
                                f"Téléchargement des membres pour {len(missing_local)} thème(s) via CoinGecko..."
                            ):
                                try:
                                    api_exporter = APILoader(cache_dir=loader.cache_dir)
                                    exported = api_exporter.update_themes_csv(missing_local)
                                    st.success(
                                        "Thèmes enregistrés en CSV : "
                                        + ", ".join(f"`{p.name}`" for p in exported.values())
                                    )
                                    st.rerun()
                                except (BacktestingCryptoError, ValueError, OSError) as exc:
                                    st.error(f"Échec du téléchargement des thèmes : {exc}")
                elif isinstance(loader, APILoader):
                    if st.button(
                        f"Exporter {len(selected_category_ids)} thème(s) en CSV (`update_themes_csv`)",
                        key="btn_export_selected_themes_csv",
                    ):
                        with st.spinner(
                            f"Export CSV des membres pour {len(selected_category_ids)} thème(s)..."
                        ):
                            try:
                                exported = loader.update_themes_csv(selected_category_ids)
                                st.success(
                                    "Thèmes enregistrés en CSV : "
                                    + ", ".join(f"`{p.name}`" for p in exported.values())
                                )
                            except (BacktestingCryptoError, ValueError, OSError) as exc:
                                st.error(f"Échec de l'export des thèmes : {exc}")

    if source_type == "API":
        st.warning(
            "⏱️ En mode **API**, le chargement de l'univers (market caps + prix historiques) "
            "peut prendre **entre 10 et 20 minutes**."
        )

    load_disabled = (
        selection_mode == "Sélection manuelle des thèmes" and len(selected_category_ids) == 0
    )

    if st.button(
        "Charger l'univers",
        type="primary",
        disabled=load_disabled,
        key="btn_load_universe",
    ):
        spinner_msg = (
            "Chargement de l'univers via API en cours (peut prendre 10 à 20 minutes)..."
            if source_type == "API"
            else "Chargement de l'univers depuis les fichiers CSV..."
        )
        with st.spinner(spinner_msg):
            try:
                theme_warnings: list[str] = []
                if selection_mode == "All themes":
                    universe_df = loader.get_universe()
                    label = "All themes (univers complet)"
                else:
                    universe_df, theme_warnings = _build_manual_theme_universe(
                        loader, selected_category_ids
                    )
                    names = [category_id_to_name.get(cid, cid) for cid in selected_category_ids]
                    preview = ", ".join(names[:4]) + ("..." if len(names) > 4 else "")
                    label = f"Thèmes sélectionnés ({len(selected_category_ids)}) : {preview}"

                date_bounds = _detect_csv_date_bounds(loader, universe_df)
                st.session_state["universe"] = universe_df
                st.session_state["universe_label"] = label
                st.session_state["date_bounds"] = date_bounds
                st.session_state["backtest_result"] = None
                st.session_state["backtest_context"] = None

                # Réinitialise les dates par défaut du backtest à la prochaine ouverture
                st.session_state.pop("bt_start_date", None)
                st.session_state.pop("bt_end_date", None)

                for warn in theme_warnings:
                    st.warning(warn)
                st.success(f"Univers chargé : **{len(universe_df)} actifs** ({label}).")
            except (BacktestingCryptoError, ValueError, OSError) as exc:
                st.error(f"Erreur lors du chargement de l'univers : {exc}")

    # Affichage de l'univers actuellement chargé
    current_universe: pd.DataFrame | None = st.session_state.get("universe")
    if isinstance(current_universe, pd.DataFrame) and not current_universe.empty:
        st.divider()
        st.markdown(f"#### Univers actif : {st.session_state.get('universe_label', '')}")

        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("Nombre d'actifs", len(current_universe))
        if "volume_usd" in current_universe.columns:
            total_vol = current_universe["volume_usd"].sum()
            m_col2.metric("Volume 24h cumulé (USD)", f"${total_vol:,.0f}")
        bounds = st.session_state.get("date_bounds")
        if bounds:
            m_col3.metric("Période CSV détectée", f"{bounds[0]} → {bounds[1]}")

        st.dataframe(current_universe, hide_index=True)


def _render_strategy_tab() -> None:
    """Onglet 3 : Strategy Selection (Selector, Weighting, Contrainte de cap)."""
    st.subheader("Configuration de la stratégie")

    col_sel, col_wgt, col_cap = st.columns(3)

    # 1. Selector (choix unique)
    with col_sel:
        st.markdown("#### 1. Sélecteur (`Selector`)")
        selector_name = st.radio(
            "Type de sélecteur (choix unique)",
            options=list(SELECTOR_DESCRIPTIONS.keys()),
            key="strategy_selector_widget",
        )
        st.caption(SELECTOR_DESCRIPTIONS[selector_name])

        universe_for_bounds: pd.DataFrame | None = st.session_state.get("universe")
        max_n_assets: int | None = (
            len(universe_for_bounds)
            if isinstance(universe_for_bounds, pd.DataFrame) and not universe_for_bounds.empty
            else None
        )
        default_n_assets = min(10, max_n_assets) if max_n_assets is not None else 10
        if "strategy_n_assets_widget" not in st.session_state:
            st.session_state["strategy_n_assets_widget"] = default_n_assets
        elif (
            max_n_assets is not None
            and st.session_state["strategy_n_assets_widget"] > max_n_assets
        ):
            st.session_state["strategy_n_assets_widget"] = max_n_assets

        n_assets = int(
            st.number_input(
                "Nombre d'actifs à sélectionner (`n_assets`)",
                min_value=1,
                max_value=max_n_assets,
                step=1,
                key="strategy_n_assets_widget",
                help=(
                    f"Maximum fixé à la taille de l'univers sélectionné ({max_n_assets} actifs)."
                    if max_n_assets is not None
                    else "Chargez un univers dans l'onglet 2 pour borner à la taille de l'univers."
                ),
            )
        )

        selector_lookback = 30
        if selector_name in ("TopMomentum", "LowVolatilitySelector"):
            min_lb = 3 if selector_name == "LowVolatilitySelector" else 2
            selector_lookback = int(
                st.number_input(
                    "Fenêtre de lookback du sélecteur (jours)",
                    min_value=min_lb,
                    max_value=360,
                    value=30,
                    step=1,
                    key="strategy_sel_lookback_widget",
                )
            )

    # 2. Weighting (choix unique)
    with col_wgt:
        st.markdown("#### 2. Pondération (`Weighting`)")
        weighting_name = st.radio(
            "Type de pondération (choix unique)",
            options=list(WEIGHTING_DESCRIPTIONS.keys()),
            key="strategy_weighting_widget",
        )
        st.caption(WEIGHTING_DESCRIPTIONS[weighting_name])

        weighting_lookback = 30
        if weighting_name == "InverseVolatilityWeighting":
            weighting_lookback = int(
                st.number_input(
                    "Fenêtre de lookback de volatilité (jours)",
                    min_value=3,
                    max_value=360,
                    value=30,
                    step=1,
                    key="strategy_wgt_lookback_widget",
                )
            )

    # 3. Contrainte de cap (facultatif)
    with col_cap:
        st.markdown("#### 3. Contrainte de cap (facultatif)")
        use_cap = st.checkbox(
            "Activer le plafonnement des poids (`cap_weight`)",
            value=False,
            key="strategy_use_cap_widget",
        )

        cap_weight: float | None = None
        if use_cap:
            min_feasible_pct = math.ceil((100.0 / n_assets) * 10) / 10
            default_pct = max(20.0, min_feasible_pct)
            cap_pct = st.slider(
                "Poids maximal par actif (%)",
                min_value=1.0,
                max_value=100.0,
                value=min(default_pct, 100.0),
                step=1.0,
                format="%.0f%%",
                key="strategy_cap_pct_widget",
            )
            cap_weight = cap_pct / 100.0

            if cap_weight * n_assets < 1.0 - 1e-9:
                st.warning(
                    f"Cap **{cap_weight:.0%}** irréalisable avec **{n_assets}** actifs "
                    f"(minimum mathématique : **{1 / n_assets:.1%}**)."
                )
            else:
                st.caption(f"Aucun actif ne dépassera **{cap_weight:.0%}** du portefeuille.")

            universe = st.session_state.get("universe")
            if isinstance(universe, pd.DataFrame) and not universe.empty:
                effective_n = min(n_assets, len(universe))
                if cap_weight * effective_n < 1.0 - 1e-9:
                    st.warning(
                        f"Votre univers actif contient **{len(universe)}** actifs : "
                        f"le cap minimal pour {effective_n} actifs est **{1 / effective_n:.1%}**."
                    )
        else:
            st.caption("Aucune contrainte de plafonnement appliquée.")

    strategy, summary = _build_strategy(
        selector_name=selector_name,
        n_assets=n_assets,
        selector_lookback=selector_lookback,
        weighting_name=weighting_name,
        weighting_lookback=weighting_lookback,
        use_cap=use_cap,
        cap_weight=cap_weight,
    )
    st.session_state["strategy"] = strategy
    st.session_state["strategy_summary"] = summary

    warmup_days = _required_history_days(strategy)
    st.divider()
    st.success(
        f"**Stratégie sélectionnée :** {summary}  \n"
        f"**Historique minimal requis (warmup) :** {warmup_days} jour(s)"
    )


def _render_backtest_results(result: BacktestResult) -> None:
    """Affiche les métriques, graphiques, tableaux de poids et exports d'un BacktestResult."""
    metrics = result.metrics()
    track = result.track_record
    rebased_track = result.rebased_track_record(100.0)

    st.markdown("### Résultats du backtest")
    st.caption(
        f"Période : **{track.index[0].date()}** → **{track.index[-1].date()}** | "
        f"Valeur : **{track.iloc[0]:.2f}** → **{track.iloc[-1]:.2f}** | "
        f"Base 100 : **100.00** → **{rebased_track.iloc[-1]:.2f}** | "
        f"Rebalancements : **{len(result.target_weights)}**"
    )

    row1 = st.columns(3)
    row1[0].metric("Rendement total", f"{metrics['rendement_total']:.2%}")
    row1[1].metric("Rendement annualisé", f"{metrics['rendement_annualise']:.2%}")
    row1[2].metric("Volatilité annualisée", f"{metrics['volatilite_annualisee']:.2%}")

    row2 = st.columns(3)
    sharpe_val = metrics["sharpe"]
    sharpe_str = "N/A" if pd.isna(sharpe_val) else f"{sharpe_val:.2f}"
    row2[0].metric("Ratio de Sharpe", sharpe_str)
    row2[1].metric("Max Drawdown", f"{metrics['max_drawdown']:.2%}")
    row2[2].metric("Turnover moyen", f"{metrics['turnover_moyen']:.2%}")

    st.divider()

    # Courbes de performance et drawdown
    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        st.markdown("#### Track record")
        track_mode = st.segmented_control(
            "Affichage du track record",
            options=["Base 100", "Valeur du portefeuille"],
            default="Base 100",
            label_visibility="collapsed",
            key="bt_track_display_mode",
        )
        if track_mode == "Valeur du portefeuille":
            st.line_chart(
                track.rename("Valeur du portefeuille"),
                alt=(
                    f"Évolution de la valeur du portefeuille de {track.iloc[0]:.2f} "
                    f"à {track.iloc[-1]:.2f}"
                ),
            )
        else:
            st.line_chart(
                rebased_track.rename("Track record (base 100)"),
                alt=(
                    f"Évolution du track record rebasé à 100, terminant à "
                    f"{rebased_track.iloc[-1]:.2f}"
                ),
            )
    with col_chart2:
        st.markdown("#### Drawdown")
        drawdown = (track / track.cummax() - 1.0).rename("Drawdown")
        st.area_chart(
            drawdown,
            alt=f"Évolution du drawdown quotidien, minimum à {metrics['max_drawdown']:.2%}",
        )

    # Allocation : derniers poids actifs
    st.markdown("#### Allocation du portefeuille")
    last_weights = result.daily_weights.iloc[-1]
    active_weights = last_weights[last_weights > 0].sort_values(ascending=False)

    col_w1, col_w2 = st.columns([1, 2])
    with col_w1:
        st.markdown("##### Derniers poids actifs")
        if not active_weights.empty:
            weights_df = active_weights.rename("Poids").to_frame()
            weights_df["Poids (%)"] = weights_df["Poids"].map(lambda x: f"{x:.2%}")
            st.dataframe(weights_df[["Poids (%)"]])
        else:
            st.info("Aucun actif détenu à la dernière date.")
    with col_w2:
        st.markdown("##### Répartition finale")
        if not active_weights.empty:
            st.bar_chart(active_weights.rename("Poids"))

    # Détails tabulaires
    with st.expander("Détails : track record, poids cibles, poids quotidiens, turnovers et résumé texte"):
        sub_t0, sub_t1, sub_t2, sub_t3, sub_t4 = st.tabs(
            [
                "Track record",
                "Poids cibles (rebalancements)",
                "Poids quotidiens",
                "Turnovers",
                "Résumé texte",
            ]
        )
        with sub_t0:
            track_table = pd.DataFrame(
                {
                    "Valeur du portefeuille": track,
                    "Track record (base 100)": rebased_track,
                }
            )
            st.dataframe(track_table)
        with sub_t1:
            st.dataframe(result.target_weights)
        with sub_t2:
            st.dataframe(result.daily_weights)
        with sub_t3:
            if result.turnovers is not None and not result.turnovers.empty:
                st.bar_chart(result.turnovers.rename("Turnover"))
                st.dataframe(result.turnovers.rename("turnover").to_frame())
            else:
                st.info("Un seul rebalancement sur la période : aucun turnover ultérieur.")
        with sub_t4:
            st.code(repr(result), language="text")

    # Exports CSV
    st.divider()
    st.markdown("#### Export des résultats (CSV)")
    dl_cols = st.columns(5)
    dl_cols[0].download_button(
        "Télécharger track_record_base_100.csv",
        data=rebased_track.to_csv(index_label="date").encode("utf-8"),
        file_name="track_record_base_100.csv",
        mime="text/csv",
        width="stretch",
    )
    dl_cols[1].download_button(
        "Télécharger track_record.csv",
        data=result.track_record.to_csv(index_label="date").encode("utf-8"),
        file_name="track_record.csv",
        mime="text/csv",
        width="stretch",
    )
    dl_cols[2].download_button(
        "Télécharger metrics.csv",
        data=metrics.to_csv(index_label="metrique").encode("utf-8"),
        file_name="metrics.csv",
        mime="text/csv",
        width="stretch",
    )
    dl_cols[3].download_button(
        "Télécharger target_weights.csv",
        data=result.target_weights.to_csv(index_label="date").encode("utf-8"),
        file_name="target_weights.csv",
        mime="text/csv",
        width="stretch",
    )
    dl_cols[4].download_button(
        "Télécharger daily_weights.csv",
        data=result.daily_weights.to_csv(index_label="date").encode("utf-8"),
        file_name="daily_weights.csv",
        mime="text/csv",
        width="stretch",
    )


def _render_backtest_tab() -> None:
    """Onglet 4 : Backtest de la stratégie sélectionnée sur l'univers déterminé."""
    st.subheader("Exécution du backtest")

    loader: DataLoader | None = st.session_state.get("loader")
    universe: pd.DataFrame | None = st.session_state.get("universe")
    strategy: Strategy | None = st.session_state.get("strategy")

    missing_prereqs: list[str] = []
    if loader is None:
        missing_prereqs.append("la source de données (onglet **1. Source Selection**)")
    if universe is None or universe.empty:
        missing_prereqs.append("l'univers (onglet **2. Universe / Theme Selection**)")
    if strategy is None:
        missing_prereqs.append("la stratégie (onglet **3. Strategy Selection**)")

    if missing_prereqs:
        st.warning("Avant de lancer le backtest, veuillez configurer : " + ", ".join(missing_prereqs) + ".")

    # Récapitulatif de la configuration qui sera utilisée
    recap_cols = st.columns(3)
    recap_cols[0].info(
        f"**Source :** {st.session_state.get('source_type') or 'Non configurée'}\n\n"
        f"`{st.session_state.get('cache_dir', '')}`"
    )
    recap_cols[1].info(
        f"**Univers :** {len(universe) if isinstance(universe, pd.DataFrame) else 0} actifs\n\n"
        f"{st.session_state.get('universe_label') or 'Non chargé'}"
    )
    recap_cols[2].info(
        f"**Stratégie :**\n\n{st.session_state.get('strategy_summary') or 'Non configurée'}"
    )

    warmup_days = _required_history_days(strategy) if strategy is not None else 30
    bounds: tuple[date, date] | None = st.session_state.get("date_bounds")

    if bounds is not None:
        min_data_date, max_data_date = bounds
        recommended_start = min(min_data_date + timedelta(days=warmup_days), max_data_date - timedelta(days=1))
        default_end = max_data_date
        st.caption(
            f"Données CSV disponibles du **{min_data_date}** au **{max_data_date}** | "
            f"Warmup requis par la stratégie : **{warmup_days} jour(s)** "
            f"(date de début minimale recommandée : **{recommended_start}**)."
        )
    else:
        yesterday = _yesterday().date()
        recommended_start = yesterday - timedelta(days=max(365 - warmup_days - 5, 30))
        default_end = yesterday

    if "bt_start_date" not in st.session_state:
        st.session_state["bt_start_date"] = recommended_start
    elif (
        bounds is not None
        and st.session_state.get("_bt_last_warmup") != warmup_days
        and st.session_state["bt_start_date"] < recommended_start
    ):
        # Ajuste automatiquement la date de début si le warmup de la stratégie a augmenté
        st.session_state["bt_start_date"] = recommended_start
    if "bt_end_date" not in st.session_state:
        st.session_state["bt_end_date"] = default_end
    st.session_state["_bt_last_warmup"] = warmup_days

    # Paramètres du backtest
    p_col1, p_col2, p_col3, p_col4, p_col5 = st.columns(5)
    with p_col1:
        start_date = st.date_input("Date de début", key="bt_start_date")
    with p_col2:
        end_date = st.date_input("Date de fin", key="bt_end_date")
    with p_col3:
        rebalancing = st.selectbox(
            "Rebalancement",
            options=list(FREQUENCIES.keys()),
            index=list(FREQUENCIES.keys()).index("monthly"),
            format_func=lambda freq: REBALANCING_LABELS.get(freq, freq),
            key="bt_rebalancing",
        )
    with p_col4:
        initial_value = float(
            st.number_input(
                "Valeur initiale",
                min_value=1.0,
                value=100.0,
                step=10.0,
                key="bt_initial_value",
            )
        )
    with p_col5:
        risk_free_rate = float(
            st.number_input(
                "Taux sans risque (annuel)",
                min_value=-0.5,
                max_value=1.0,
                value=0.0,
                step=0.005,
                format="%.4f",
                key="bt_risk_free_rate",
            )
        )

    if end_date <= start_date:
        st.error("La date de fin doit être strictement postérieure à la date de début.")
    elif bounds is not None and start_date < bounds[0] + timedelta(days=warmup_days):
        st.warning(
            f"La date de début ({start_date}) laisse moins de {warmup_days} jours de warmup "
            f"depuis le début des données ({bounds[0]}). "
            f"Choisissez au moins le **{bounds[0] + timedelta(days=warmup_days)}**."
        )

    can_run = (
        loader is not None
        and universe is not None
        and not universe.empty
        and strategy is not None
        and end_date > start_date
    )

    if st.button("Lancer le backtest", type="primary", disabled=not can_run, key="btn_run_backtest"):
        config = {
            "start": pd.Timestamp(start_date),
            "end": pd.Timestamp(end_date),
            "universe": universe,
            "strategy": strategy,
            "rebalancing": rebalancing,
            "initial_value": initial_value,
            "risk_free_rate": risk_free_rate,
            "source": loader,
        }
        with st.spinner("Exécution du backtest en cours..."):
            try:
                result = run_backtest(config)
                st.session_state["backtest_result"] = result
                st.session_state["backtest_context"] = {
                    "strategy": st.session_state.get("strategy_summary"),
                    "universe": st.session_state.get("universe_label"),
                    "n_assets_universe": len(universe),
                    "rebalancing": rebalancing,
                }
                st.success("Backtest terminé avec succès.")
            except (BacktestingCryptoError, ValueError, OSError) as exc:
                st.error(f"Erreur lors du backtest : {exc}")

    result: BacktestResult | None = st.session_state.get("backtest_result")
    if result is not None:
        st.divider()
        ctx = st.session_state.get("backtest_context") or {}
        if ctx:
            st.caption(
                f"Résultat pour : **{ctx.get('strategy', '')}** | "
                f"Univers : **{ctx.get('universe', '')}** ({ctx.get('n_assets_universe', '?')} actifs) | "
                f"Rebalancement : **{ctx.get('rebalancing', '')}**"
            )
        _render_backtest_results(result)


def main() -> None:
    """Point d'entrée principal de l'application Streamlit."""
    st.set_page_config(
        page_title="Backtesting Crypto Strats",
        page_icon="📈",
        layout="wide",
    )
    _init_session_state()

    st.title("📈 Backtesting de Stratégies Crypto Long-Only")
    st.caption(
        "Configurez la source de données, l'univers d'investissement et votre stratégie, "
        "puis lancez le backtest."
    )

    tab_source, tab_universe, tab_strategy, tab_backtest = st.tabs(
        [
            "1. Source Selection",
            "2. Universe / Theme Selection",
            "3. Strategy Selection",
            "4. Backtest",
        ]
    )

    with tab_source:
        _render_source_tab()
    with tab_universe:
        _render_universe_tab()
    with tab_strategy:
        _render_strategy_tab()
    with tab_backtest:
        _render_backtest_tab()

    # Rendu en fin de script pour refléter les mises à jour effectuées dans les onglets
    _render_sidebar_summary()


def _is_running_in_streamlit() -> bool:
    """Indique si le script est déjà exécuté dans un contexte Streamlit actif."""
    try:
        from streamlit.runtime import exists
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return bool(exists() and get_script_run_ctx() is not None)
    except Exception:
        return False


def _launch_streamlit() -> None:
    """Démarre Streamlit automatiquement lorsque le fichier est lancé via python / PyCharm Run."""
    from streamlit.web import cli as stcli

    pythonpath_entries = [str(PROJECT_ROOT)]
    existing_pythonpath = os.environ.get("PYTHONPATH")
    if existing_pythonpath:
        pythonpath_entries.append(existing_pythonpath)
    os.environ["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)

    sys.argv = [
        "streamlit",
        "run",
        str(Path(__file__).resolve()),
        *sys.argv[1:],
    ]
    sys.exit(stcli.main())


def launch_streamlit() -> None:
    """Exécute l'interface si déjà sous Streamlit, sinon lance automatiquement le serveur Streamlit."""
    if _is_running_in_streamlit():
        main()
    else:
        _launch_streamlit()

if __name__ == "__main__":
    launch_streamlit()
