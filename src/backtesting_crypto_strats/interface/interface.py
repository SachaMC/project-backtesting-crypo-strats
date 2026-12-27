"""Interface Streamlit. Depuis la racine : streamlit run src/backtesting_crypto_strats/interface/interface.py"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from backtesting_crypto_strats.data.data_loader.csv_loader import CSVLoader
from backtesting_crypto_strats.data.data_loader.api_loader import APILoader
from src.backtesting_crypto_strats.exceptions import (DataSourceError, MarketCapHistoryError,
                                                      MissingDataError, UnknownThemeError)
from src.backtesting_crypto_strats.index.index_creation import IndexCreation

ERRORS = (DataSourceError, MarketCapHistoryError, MissingDataError, UnknownThemeError, ValueError)

st.set_page_config(page_title="Indices crypto", page_icon=":material/monitoring:", layout="wide")


@st.cache_resource(show_spinner="Récupération via l'API (plusieurs minutes)...")
def fetch_once(folder: str) -> None:
    """Exécutée une seule fois tant que l'application tourne (résultat mis en cache)."""
    from backtesting_crypto_strats.data.api_downloader.binance_data import BinanceData
    from backtesting_crypto_strats.data.api_downloader.coingecko_data import CoinGeckoData

    live = CoinGeckoData(cache_dir=folder)
    paths = live.fetch_and_save_all()
    universe = pd.read_csv(paths["universe"])
    symbols = dict(zip(universe["coin_id"], universe["binance_symbol"]))
    data = BinanceData().get_historical_price(
        list(symbols.values()),
        live._window_start().to_pydatetime(),
        live._yesterday().to_pydatetime())
    prices = pd.DataFrame({
        cid: pd.Series({c["timestamp"].replace(tzinfo=None): c["close"] for c in data[sym]},
                       dtype=float)
        for cid, sym in symbols.items()})
    prices.sort_index().to_csv(live.cache_dir / "prices.csv", index_label="date")


CANDIDATE_THEMES = ["layer-1", "layer-2", "smart-contract-platform",
                    "decentralized-finance-defi", "artificial-intelligence",
                    "meme-token", "gaming", "infrastructure", "real-world-assets-rwa"]


def fetch_themes(folder: str) -> None:
    """Récupère via l'API les thèmes candidats absents des CSV."""
    from backtesting_crypto_strats.data.api_downloader.coingecko_data import CoinGeckoData

    live = CoinGeckoData(cache_dir=folder)
    for theme in CANDIDATE_THEMES:
        if not (Path(folder) / f"theme_members_{theme}.csv").exists():
            try:
                live.save_csv(live.get_theme_members(theme), f"theme_members_{theme}")
            except Exception as exc:
                st.warning(f"Thème {theme} non récupéré : {exc}")


@st.cache_data(show_spinner="Lecture des fichiers CSV...")
def load_data(folder: str):
    """Lit les CSV une seule fois ; le cache est vidé après un chargement API."""
    path = Path(folder)
    source = CSVLoader(path)
    universe = source.get_universe()
    ids = universe["coin_id"].tolist()
    caps = source.get_market_caps(ids)
    prices = None
    if (path / "prices.csv").exists():
        prices = pd.read_csv(path / "prices.csv", index_col=0, parse_dates=True)
        prices = prices.loc[:, prices.columns.isin(ids)]
    categories = source.get_categories()
    themes = {p.stem.removeprefix("theme_members_"): pd.read_csv(p)
              for p in sorted(path.glob("theme_members_*.csv"))}
    return universe, caps, prices, categories, themes


# ---------------------------------------------------------------- barre latérale
default_dir = ROOT / "data_cache"
if not default_dir.is_dir():
    default_dir = ROOT / "src" / "data_cache"

with st.sidebar:
    st.header("Données")
    data_dir = Path(st.text_input("Dossier des données", str(default_dir)))
    clicked = st.button("Charger les données", type="primary",
                        icon=":material/download:", width="stretch")
    st.caption("Premier clic : API. Clics suivants : fichiers CSV.")

st.title("Indices crypto")

if clicked:
    try:
        fetch_once(str(data_dir))
    except Exception as exc:  # en cas d'échec, on retente au prochain clic
        st.warning(f"API indisponible, lecture des CSV existants : {exc}")
    load_data.clear()
    st.session_state["loaded"] = True

if not st.session_state.get("loaded"):
    st.info("Cliquez sur « Charger les données » dans la barre latérale.")
    st.stop()

try:
    universe, caps, prices, categories, themes = load_data(str(data_dir))
except ERRORS as exc:
    st.error(f"Données indisponibles : {exc}")
    st.stop()
ids = universe["coin_id"].tolist()

with st.container(horizontal=True):
    st.metric("Actifs", len(ids), border=True)
    st.metric("Dernière donnée", f"{caps.index.max():%d/%m/%Y}", border=True)
    st.metric("Thèmes exportés", len(themes), border=True)

tab_assets, tab_index = st.tabs([":material/database: Actifs",
                                 ":material/tune: Création de l'indice personnalisé"])

# ---------------------------------------------------------------- onglet Actifs
with tab_assets:
    with st.container(border=True):
        st.subheader("Comparer des actifs (base 100)")
        choices = {"Market cap": caps}
        if prices is not None:
            choices = {"Prix": prices, **choices}
        measure = st.segmented_control("Mesure", list(choices), default=list(choices)[0],
                                       required=True)
        coins = st.multiselect("Actifs", list(choices[measure].columns),
                               default=list(choices[measure].columns[:3]))
        if coins:
            data = choices[measure][coins]
            st.line_chart(data / data.bfill().iloc[0] * 100,
                          alt="Évolution en base 100 des actifs choisis")

    st.subheader("Données détaillées")
    view = st.segmented_control("Tableau", ["Univers", "Market caps", "Prix", "Thèmes"],
                                default="Univers", required=True)
    if view == "Univers":
        st.dataframe(universe, hide_index=True, alt="Actifs de l'univers", column_config={
            "coin_id": "Actif", "base": "Symbole", "binance_symbol": "Paire Binance",
            "volume_usd": st.column_config.NumberColumn("Volume (USD)", format="compact")})
    elif view == "Market caps":
        st.dataframe(caps, alt="Market caps quotidiennes en USD")
    elif view == "Prix":
        if prices is None:
            st.info("Fichier prices.csv absent.")
        else:
            st.dataframe(prices, alt="Prix de clôture quotidiens")
    else:
        st.dataframe(categories, hide_index=True, alt="Liste des catégories CoinGecko")
        for theme, members in themes.items():
            with st.expander(f"Membres de {theme}"):
                st.dataframe(members, hide_index=True, alt=f"Membres du thème {theme}")

# ---------------------------------------------------------------- onglet Indice
with tab_index:
    settings, output = st.columns([1, 2])

    with settings.container(border=True):
        kind = st.segmented_control(
            "Type d'indice",
            ["Market", "Thématique", "Quant", "Market + Quant", "Thématique + Quant"],
            default="Market", required=True)
        has_market, has_theme, has_quant = (k in kind for k in ("Market", "Thématique", "Quant"))

        last = caps.index.max() + pd.Timedelta(days=1)
        date = st.date_input("Date de rebalancement", value=last,
                             min_value=caps.index.min() + pd.Timedelta(days=30), max_value=last)
        max_weight = st.slider("Poids maximal par actif (%)", 5, 100, 100, 5) / 100
        ready = True
        theme = None

        if has_market or has_theme:
            st.markdown("**Composante " + ("market" if has_market else "thématique") + "**")
            if has_theme:
                if st.button("Récupérer les thèmes", icon=":material/sync:"):
                    with st.spinner("Récupération des thèmes..."):
                        fetch_themes(str(data_dir))
                    load_data.clear()
                    themes = load_data(str(data_dir))[4]
                eligible = IndexCreation(CSVLoader(data_dir)).get_eligible_themes(caps, list(themes))
                names = dict(zip(categories["category_id"], categories["name"]))
                if eligible:
                    theme = st.selectbox(
                        "Thème", list(eligible),
                        format_func=lambda t: f"{names.get(t, t)} ({eligible[t]} actifs)")
                else:
                    ready = False
                    st.warning("Aucun thème d'au moins 8 actifs : récupérez les thèmes.")
            n_cap = st.number_input("Nombre d'actifs", 1, len(ids), min(10, len(ids)), key="n_cap")
            combined = has_quant  # le quant ne fera que redistribuer les poids
            equal_cap = True if combined else st.toggle("Équipondérée", key="equal_cap")

        if has_quant:
            st.markdown("**Composante quant (momentum 30 jours)**")
            if prices is None:
                ready = False
                st.warning("Le fichier prices.csv est nécessaire.")
            options = ["Équipondérée", "Inverse de la volatilité"]
            if has_market or has_theme:
                options = ["Selon le momentum", "Inverse de la volatilité"]
            else:
                n_quant = st.number_input("Nombre d'actifs", 1, len(ids), min(10, len(ids)),
                                          key="n_quant")
            weighting = st.segmented_control("Pondération", options, default=options[0],
                                             required=True, key=f"weighting_{kind}")

        create = st.button("Créer l'indice", type="primary", icon=":material/add_chart:",
                           width="stretch", disabled=not ready)

    if create:
        creator = IndexCreation(CSVLoader(data_dir))
        try:
            quant_prices = prices
            if has_market or has_theme:
                cap_limit = 1.0 if has_quant else max_weight  # pas de plafond en présélection
                if has_market:
                    out = creator.get_weights_market_index(caps, n_cap, date, cap_limit, equal_cap)
                else:
                    out = creator.get_weights_thematic_index(caps, n_cap, date, theme,
                                                             cap_limit, equal_cap)
                if has_quant:  # le quant ne choisit que dans la présélection
                    selected = out["weights"]["coin_id"]
                    quant_prices = prices.loc[:, prices.columns.isin(selected)]
                    n_quant = len(selected)  # tous les actifs de l'indice sont gardés
            if has_quant:
                out = creator.get_weights_quant_index(
                    quant_prices, date, weighting == "Équipondérée",
                    n_asset=n_quant, max_weight=max_weight,
                    by_momentum=weighting == "Selon le momentum")
        except ERRORS as exc:
            st.session_state.pop("index", None)
            output.error(str(exc))
        else:
            weights = out["weights"].set_index("coin_id")["weight"]
            weights = weights[weights > 0].sort_values(ascending=False)
            st.session_state["index"] = (f"{kind} au {date:%d/%m/%Y}", weights)

    with output:
        if "index" not in st.session_state:
            st.info("Réglez les paramètres puis cliquez sur « Créer l'indice ».")
        else:
            label, weights = st.session_state["index"]
            st.subheader(label)
            st.caption(f"{len(weights)} actifs, poids le plus élevé : {weights.max():.1%}")
            st.bar_chart(weights * 100, horizontal=True, sort=False, y_label="", x_label="Poids (%)",
                         alt=f"{weights.index[0]} a le poids le plus élevé")
            table = weights.rename("weight").rename_axis("coin_id").reset_index()
            st.dataframe(table.assign(weight=table["weight"] * 100), hide_index=True,
                         alt="Poids de chaque actif", column_config={
                             "coin_id": "Actif",
                             "weight": st.column_config.ProgressColumn(
                                 "Poids", format="%.1f %%", min_value=0, max_value=100)})
            st.download_button("Télécharger les poids (CSV)", table.to_csv(index=False),
                               "poids.csv", "text/csv", icon=":material/download:")