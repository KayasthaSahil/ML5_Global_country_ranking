import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Volatility Fingerprinting & Country Archetypes", layout="wide")


@st.cache_data
def load_data():
    df = pd.read_csv("global_country_rankings_2000_2026.csv")
    df = df.sort_values(["Country", "Year"]).reset_index(drop=True)
    return df


@st.cache_data
def compute_volatility(df, n_clusters):
    rank_cols = [c for c in df.columns if c.endswith("Rank")]

    yearly_change = df.groupby("Country")[rank_cols].diff().abs()
    yearly_change["Country"] = df["Country"]
    volatility = yearly_change.groupby("Country")[rank_cols].mean()
    volatility.columns = [c.replace("_Rank", "_Volatility") for c in volatility.columns]

    scaler = StandardScaler()
    scaled = scaler.fit_transform(volatility)

    kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10)
    volatility["Cluster"] = kmeans.fit_predict(scaled)

    pca = PCA(n_components=2, random_state=0)
    coords = pca.fit_transform(scaled)
    volatility["PC1"], volatility["PC2"] = coords[:, 0], coords[:, 1]

    profile = volatility.groupby("Cluster")[
        [c for c in volatility.columns if c.endswith("Volatility")]
    ].mean()

    def name_archetypes(profile):
        total = profile.sum(axis=1)
        gini_share = profile["Gini_Volatility"] / total

        names = pd.Series(index=profile.index, dtype=object)
        frozen_id = total.idxmin()
        overhaul_id = total.idxmax()
        names[frozen_id] = "Frozen"
        names[overhaul_id] = "Systemic overhaul"

        remaining = [c for c in profile.index if c not in (frozen_id, overhaul_id)]
        if remaining:
            gini_driven_id = gini_share[remaining].idxmax()
            names[gini_driven_id] = "Erratic (Gini-driven)"
            for c in remaining:
                if c != gini_driven_id:
                    names[c] = "Gradual mover"
        return names

    archetype_names = name_archetypes(profile)
    volatility["Archetype"] = volatility["Cluster"].map(archetype_names)

    return volatility, profile, rank_cols


df = load_data()

st.title("Volatility Fingerprinting & Country Archetypes")
st.caption(
    "Clusters countries by how erratically their global rankings move year-to-year "
    "(2000-2026), not by their absolute rank."
)

n_clusters = st.sidebar.slider("Number of archetypes (clusters)", 2, 6, 4)
volatility, profile, rank_cols = compute_volatility(df, n_clusters)

archetype_filter = st.sidebar.multiselect(
    "Filter by archetype", volatility["Archetype"].unique(), default=list(volatility["Archetype"].unique())
)
filtered = volatility[volatility["Archetype"].isin(archetype_filter)]

col1, col2, col3 = st.columns(3)
col1.metric("Countries", len(volatility))
col2.metric("Archetypes found", volatility["Archetype"].nunique())
col3.metric("Most volatile index", profile.mean().idxmax().replace("_Volatility", ""))

st.subheader("Countries in volatility-fingerprint space")
fig_scatter = px.scatter(
    filtered.reset_index(),
    x="PC1", y="PC2",
    color="Archetype",
    hover_name="Country",
    title="Each point is one country, positioned by how it moves across all 10 indices",
)
st.plotly_chart(fig_scatter, use_container_width=True)

left, right = st.columns(2)

with left:
    st.subheader("Average volatility by index")
    volatility_cols = [c for c in volatility.columns if c.endswith("Volatility")]
    avg_volatility = volatility[volatility_cols].mean().sort_values()
    fig_bar = px.bar(
        avg_volatility, orientation="h",
        labels={"value": "Avg year-over-year rank change", "index": ""},
        title="Which indices move the most across all countries?",
    )
    fig_bar.update_layout(showlegend=False)
    st.plotly_chart(fig_bar, use_container_width=True)

with right:
    st.subheader("Archetype volatility profile")
    fig_heat = px.imshow(
        profile,
        text_auto=".1f",
        aspect="auto",
        color_continuous_scale="YlOrRd",
        title="Average volatility per index, by cluster",
    )
    st.plotly_chart(fig_heat, use_container_width=True)

st.subheader("Country trajectory explorer")
country = st.selectbox("Pick a country", sorted(volatility.index))
archetype = volatility.loc[country, "Archetype"]
st.write(f"**{country}** is archetype: **{archetype}**")

sub = df[df["Country"] == country]
metrics = st.multiselect(
    "Indices to plot", rank_cols,
    default=["GDP_Per_Capita_Rank", "Gini_Rank", "Happiness_Rank"],
)
if metrics:
    fig_line = px.line(sub, x="Year", y=metrics, title=f"{country} — rank over time (lower = better)")
    fig_line.update_yaxes(autorange="reversed")
    st.plotly_chart(fig_line, use_container_width=True)

st.subheader("All countries")
st.dataframe(
    filtered[["Archetype"] + [c for c in filtered.columns if c.endswith("Volatility")]]
    .sort_values("Archetype"),
    use_container_width=True,
)
