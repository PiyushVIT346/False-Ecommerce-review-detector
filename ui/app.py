import streamlit as st
import requests
from pyvis.network import Network
import streamlit.components.v1 as components

st.set_page_config(page_title="Live Amazon Review Fraud Detector", layout="wide")
st.title("Live Amazon Review Manipulation Detector (GraphSAGE + SerpApi)")

col_a, col_b, col_c = st.columns([2, 1, 1])
with col_a:
    asin = st.text_input("Enter Live Amazon ASIN:", value="B08N5WRWNW")
with col_b:
    domain = st.selectbox("Amazon Domain", ["amazon.in", "amazon.com", "amazon.co.uk"])
with col_c:
    threshold = st.slider("Fraud Threshold", 0.30, 0.95, 0.65, 0.05)

if st.button("Fetch Live Reviews & Run GNN"):
    with st.spinner("Fetching live reviews from Amazon via SerpApi & running GraphSAGE..."):
        resp = requests.get(
            f"http://api:8000/analyze-live/{asin}",
            params={"domain": domain, "threshold": threshold},
            timeout=30,
        )
    if resp.status_code != 200:
        st.error(f"API Error: {resp.text}")
    else:
        data = resp.json()
        meta = data["product"]
        reviewers = data.get("reviewers", [])

        st.subheader(meta.get("title", asin))
        if not reviewers:
            st.warning(data.get("message", "No reviews found."))
        else:
            flagged = sum(1 for r in reviewers if r["flagged"])
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Product Rating", f"{meta.get('rating', 0)} ★")
            m2.metric("Reviewers Analyzed", len(reviewers))
            m3.metric("Flagged Accounts", flagged)
            m4.metric("Risk Rate", f"{(flagged / len(reviewers)) * 100:.1f}%")

            net = Network(height="500px", width="100%", bgcolor="#0e1117", font_color="white")
            net.add_node(f"P_{asin}", label=f"ASIN: {asin}", color="#3b82f6", size=30, shape="box")

            for r in reviewers:
                color = "#ef4444" if r["flagged"] else "#22c55e"
                net.add_node(
                    f"U_{r['user_id']}",
                    label=f"{r['user_id']} ({r['fraud_score']})",
                    color=color,
                    title=f"Rating: {r['rating']} | Verified: {r['verified']} | Score: {r['fraud_score']}",
                )
                net.add_edge(f"U_{r['user_id']}", f"P_{asin}", color=color, value=r["rating"])

            net.save_graph("live_graph.html")
            with open("live_graph.html", "r", encoding="utf-8") as f:
                components.html(f.read(), height=520)

            st.dataframe(reviewers, use_container_width=True)