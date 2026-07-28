import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Volatility Fingerprinting & Country Archetypes", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


@st.cache_data
def load_data():
    df = pd.read_csv("global_country_rankings_2000_2026.csv")
    df = df.sort_values(["Country", "Year"]).reset_index(drop=True)
    return df


@st.cache_data
def score_countries(df, _model):
    rank_cols = _model["rank_cols"]

    # same feature engineering used to train the model: mean absolute year-over-year change
    yearly_change = df.groupby("Country")[rank_cols].diff().abs()
    yearly_change["Country"] = df["Country"]
    volatility = yearly_change.groupby("Country")[rank_cols].mean()
    volatility.columns = [c.replace("_Rank", "_Volatility") for c in volatility.columns]

    scaled = _model["scaler"].transform(volatility)
    volatility["Cluster"] = _model["kmeans"].predict(scaled)
    coords = _model["pca"].transform(scaled)
    volatility["PC1"], volatility["PC2"] = coords[:, 0], coords[:, 1]
    volatility["Archetype"] = volatility["Cluster"].map(_model["archetype_names"])

    profile = volatility.groupby("Cluster")[
        [c for c in volatility.columns if c.endswith("Volatility")]
    ].mean()

    return volatility, profile


model = load_model()
df = load_data()
volatility, profile = score_countries(df, model)
rank_cols = model["rank_cols"]

st.title("Volatility Fingerprinting & Country Archetypes")
st.caption(
    "Clusters countries by how erratically their global rankings move year-to-year "
    "(2000-2026), not by their absolute rank. Archetypes come from a model trained "
    "in the companion notebook (model.pkl)."
)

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
