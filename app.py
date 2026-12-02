from __future__ import annotations

import pandas as pd
import streamlit as st
from mlxtend.frequent_patterns import apriori, association_rules

DATA_PATH = "bread basket.csv"
MIN_SUPPORT = 0.01
METRIC = "lift"
MIN_THRESHOLD = 1


@st.cache_data
def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Baca dan siapkan dataset sekali saja; hasilnya di-cache untuk setiap rerun."""
    df = pd.read_csv(path)
    dt = pd.to_datetime(df.pop("date_time"), format="%d-%m-%Y %H:%M")
    df["month"] = dt.dt.month_name()
    df["day"] = dt.dt.day_name()
    return df


@st.cache_data(show_spinner="Menghitung aturan asosiasi...")
def mine_rules(period_day: str, weekday_weekend: str, month: str, day: str) -> pd.DataFrame | None:
    """Jalankan Apriori untuk satu kombinasi filter.

    Di-cache per kombinasi filter, sehingga mengganti item saja tidak memicu
    perhitungan ulang. Mengembalikan None jika tidak ada transaksi yang cocok.
    """
    df = load_data()
    mask = (
        (df["period_day"] == period_day)
        & (df["weekday_weekend"] == weekday_weekend)
        & (df["month"] == month)
        & (df["day"] == day)
    )
    data = df.loc[mask, ["Transaction", "Item"]]
    if data.empty:
        return None

    # Matriks one-hot boolean: baris = transaksi, kolom = item.
    basket = pd.crosstab(data["Transaction"], data["Item"]).gt(0)

    frequent_itemsets = apriori(basket, min_support=MIN_SUPPORT, use_colnames=True)
    if frequent_itemsets.empty:
        return pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])

    rules = association_rules(
        frequent_itemsets,
        num_itemsets=len(basket),
        metric=METRIC,
        min_threshold=MIN_THRESHOLD,
    )[["antecedents", "consequents", "support", "confidence", "lift"]]
    return rules.sort_values("confidence", ascending=False)


def recommend(rules: pd.DataFrame, item: str) -> str | None:
    """Ambil consequent dari aturan dengan confidence tertinggi untuk antecedent {item}."""
    target = frozenset([item])
    match = rules.loc[rules["antecedents"].map(lambda a: a == target), "consequents"]
    return None if match.empty else ", ".join(match.iloc[0])


df = load_data()

st.title("Bread Basket Analysis menggunakan apriori")

item = st.selectbox("Pilih Item", df["Item"].unique())
period_day = st.selectbox("Pilih Waktu", ["Morning", "Afternoon", "Evening"])
weekday_weekend = st.selectbox("Pilih Hari", ["Weekday", "Weekend"])
month = st.select_slider("Pilih Bulan", df["month"].unique())
day = st.select_slider("Pilih Hari", df["day"].unique())

rules = mine_rules(period_day.lower(), weekday_weekend.lower(), month, day)

if rules is None:
    st.error("Data tidak ditemukan")
elif (result := recommend(rules, item)) is not None:
    st.markdown("Hasil Rekomendasi : ")
    st.success(f"Jika konsumen membeli **{item}**, maka membeli **{result}** secara bersamaan")
else:
    st.error("Tidak ada rekomendasi yang ditemukan untuk item ini.")
