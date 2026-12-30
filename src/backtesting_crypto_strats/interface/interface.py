"""Interface Streamlit. Depuis la racine : streamlit run src/backtesting_crypto_strats/interface/interface.py"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.backtesting_crypto_strats.backtest.backtest import Backtest
from src.backtesting_crypto_strats.data.data_loaders.api_loader import APILoader
from src.backtesting_crypto_strats.data.data_loaders.csv_loader import CSVLoader
from src.backtesting_crypto_strats.data.data_loaders.fallback_data import FallbackData
from src.backtesting_crypto_strats.strategy.contraintes import Constraints
from src.backtesting_crypto_strats.strategy.selection import TopMarketCap, TopMomentum
from src.backtesting_crypto_strats.strategy.strategy import Strategy
from src.backtesting_crypto_strats.strategy.weighting import (
    EqualWeighting, InverseVolatilityWeighting, MarketCapWeighting)

THEMES = ["layer-1", "layer-2", "smart-contract-platform", "decentralized-finance-defi",
          "artificial-intelligence", "meme-token", "gaming", "infrastructure",
          "real-world-assets-rwa"]
SELECTORS = {"Market cap": TopMarketCap, "Momentum 30 jours": TopMomentum}
WEIGHTINGS = {"Équipondérée": EqualWeighting, "Market cap": MarketCapWeighting,
              "Inverse de la volatilité": InverseVolatilityWeighting}
ONE_DAY = pd.Timedelta(days=1)

st.set_page_config(page_title="Indices crypto", page_icon=":material/monitoring:", layout="wide")


def make_source(folder: str) -> FallbackData:
    """CSV s'ils couvrent la demande, sinon API."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    return FallbackData(APILoader(cache_dir=folder), CSVLoader(folder))


@st.cache_data(show_spinner="Chargement (plusieurs minutes si les CSV sont absents)...")
def load_base(folder: str):
    """Univers, market caps et catégories ; exportés en CSV au premier chargement."""
    source = make_source(folder)
    files = ["universe.csv", "market_caps.csv", "categories.csv"]
    if not all((Path(folder) / f).exists() for f in files):
        source.primary.coingecko.fetch_and_save_all()
    universe = source.get_universe()
    caps = source.get_market_caps(universe["coin_id"].tolist())
    return universe, caps, source.get_categories()


def theme_ids(folder: str, theme: str) -> list[str]:
    source = make_source(folder)
    members = source.get_theme_members(theme)
    path = Path(folder) / f"theme_members_{theme}.csv"
    if not path.exists():  # évite de rappeler l'API la prochaine fois
        members.to_csv(path, index=False)
    return [c for c in universe["coin_id"] if c in set(members["coin_id"])]


def strategy_form(key: str):
    """Choix de l'univers et de la stratégie, communs aux onglets Indice et Backtest."""
    kind = st.segmented_control("Univers", ["Tout", "Thème", "Liste"], default="Tout",
                                required=True, key=f"{key}_kind")
    spec = {}
    if kind == "Thème":
        spec = {"theme": st.selectbox("Thème", THEMES, key=f"{key}_theme")}
    elif kind == "Liste":
        spec = {"assets": st.multiselect("Actifs", ids, default=ids[:5], key=f"{key}_assets")}

    selector = st.selectbox("Sélection", list(SELECTORS), key=f"{key}_sel")
    n_assets = st.number_input("Nombre d'actifs", 1, len(ids), min(10, len(ids)), key=f"{key}_n")
    weighting = st.selectbox("Pondération", list(WEIGHTINGS), key=f"{key}_w")
    cap = st.slider("Poids maximal par actif (%)", 5, 100, 100, 5, key=f"{key}_cap") / 100
    strategy = Strategy(SELECTORS[selector](n_assets), WEIGHTINGS[weighting](), Constraints(cap))
    return spec, strategy


def index_weights(folder: str, spec: dict, strategy: Strategy, date) -> pd.Series:
    if "theme" in spec:
        assets = theme_ids(folder, spec["theme"])
    else:
        assets = spec.get("assets", ids)
    date = pd.Timestamp(date)
    prices = make_source(folder).get_historical_prices(assets, date - 31 * ONE_DAY, date - ONE_DAY)
    return strategy.target_weights(prices, caps[caps.columns.intersection(prices.columns)], date)


# ---------------------------------------------------------------- données
with st.sidebar:
    st.header("Données")
    folder = st.text_input("Dossier des données", str(ROOT / "data_cache"))
    if st.button("Charger les données", type="primary", width="stretch"):
        st.session_state["folder"] = folder
    refresh = st.button("Actualiser via l'API", width="stretch")
    st.caption("Les CSV sont utilisés en priorité, l'API complète ce qui manque.")

st.title("Indices crypto")

try:
    if refresh:
        with st.spinner("Téléchargement via l'API..."):
            make_source(folder).primary.coingecko.fetch_and_save_all()
        load_base.clear()
        st.session_state["folder"] = folder
    if st.session_state.get("folder") != folder:
        st.info("Cliquez sur « Charger les données » dans la barre latérale.")
        st.stop()
    universe, caps, categories = load_base(folder)
except Exception as exc:
    st.error(f"Données indisponibles : {exc}")
    st.stop()
ids = universe["coin_id"].tolist()
first_day, last_day = caps.index.min(), caps.index.max()

with st.container(horizontal=True):
    st.metric("Actifs", len(ids), border=True)
    st.metric("Dernière donnée", f"{last_day:%d/%m/%Y}", border=True)

tab_assets, tab_index, tab_backtest = st.tabs(["Actifs", "Création de l'indice", "Backtest"])

# ---------------------------------------------------------------- onglet Actifs
with tab_assets:
    measure = st.segmented_control("Mesure", ["Market cap", "Prix"], default="Market cap",
                                   required=True)
    coins = st.multiselect("Comparer (base 100)", ids, default=ids[:3])
    if coins:
        try:
            data = (caps[coins] if measure == "Market cap" else
                    make_source(folder).get_historical_prices(coins, first_day, last_day))
            st.line_chart(data / data.bfill().iloc[0] * 100)
        except Exception as exc:
            st.error(str(exc))
    with st.expander("Univers"):
        st.dataframe(universe, hide_index=True)
    with st.expander("Catégories"):
        st.dataframe(categories, hide_index=True)

# ---------------------------------------------------------------- onglet Indice
with tab_index:
    settings, output = st.columns([1, 2])
    with settings.container(border=True):
        spec, strategy = strategy_form("index")
        date = st.date_input("Date de rebalancement", value=last_day + ONE_DAY,
                             min_value=first_day + ONE_DAY, max_value=last_day + ONE_DAY)
        create = st.button("Créer l'indice", type="primary", width="stretch")
    with output:
        if create:
            try:
                weights = index_weights(folder, spec, strategy, date)
                st.session_state["index"] = weights.sort_values(ascending=False).rename("poids")
            except Exception as exc:
                st.session_state.pop("index", None)
                st.error(str(exc))
        if "index" in st.session_state:
            weights = st.session_state["index"]
            st.bar_chart(weights * 100, horizontal=True, sort=False, x_label="Poids (%)")
            st.dataframe(weights)
            st.download_button("Télécharger les poids (CSV)",
                               weights.to_csv(index_label="coin_id"), "poids.csv", "text/csv")

# ---------------------------------------------------------------- onglet Backtest
with tab_backtest:
    settings, output = st.columns([1, 2])
    with settings.container(border=True):
        spec, strategy = strategy_form("bt")
        start = st.date_input("Début", value=first_day + ONE_DAY,
                              min_value=first_day + ONE_DAY, max_value=last_day)
        end = st.date_input("Fin", value=last_day,
                            min_value=first_day + ONE_DAY, max_value=last_day)
        rebalancing = st.selectbox("Rebalancement", ["daily", "weekly", "monthly", "quarterly"],
                                   index=2)
        initial = st.number_input("Valeur initiale", min_value=1.0, value=100.0)
        risk_free = st.number_input("Taux sans risque (%)", value=0.0, step=0.5) / 100
        launch = st.button("Lancer le backtest", type="primary", width="stretch")
    with output:
        if launch:
            config = {"start": start, "end": end, "universe": spec, "strategy": strategy,
                      "rebalancing": rebalancing, "initial_value": initial,
                      "risk_free_rate": risk_free, "source": make_source(folder)}
            try:
                if "theme" in spec:
                    theme_ids(folder, spec["theme"])  # enregistre les membres
                with st.spinner("Backtest en cours..."):
                    st.session_state["result"] = Backtest(config).run()
            except Exception as exc:
                st.session_state.pop("result", None)
                st.error(str(exc))
        if "result" not in st.session_state:
            st.info("Réglez les paramètres puis lancez le backtest.")
        else:
            result = st.session_state["result"]
            m = result.metrics()
            with st.container(horizontal=True):
                for name, value in m.items():
                    ratio = name in ("sharpe", "calmar")
                    st.metric(name.replace("_", " ").capitalize(),
                              f"{value:.2f}" if ratio else f"{value:.2%}", border=True)
            st.subheader("Track record")
            st.line_chart(result.track_record)
            st.subheader("Poids effectifs quotidiens")
            st.area_chart(result.daily_weights)
            st.subheader("Poids cibles à chaque rebalancement")
            st.dataframe(result.target_weights)
            exports = {"track_record": result.track_record,
                       "poids_cibles": result.target_weights,
                       "poids_quotidiens": result.daily_weights,
                       "metriques": m}
            with st.container(horizontal=True):
                for name, data in exports.items():
                    st.download_button(f"{name}.csv", data.to_csv(), f"{name}.csv", "text/csv")