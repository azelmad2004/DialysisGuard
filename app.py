import streamlit as st
from ui import pages

st.set_page_config(page_title="FistulaVision AI", page_icon="🩺", layout="wide")
st.logo("docs/logo.svg", size="large")
nav = st.navigation([
    st.Page(pages.home, title="Home", default=True),
    st.Page(pages.workspace, title="Image workspace", url_path="workspace"),
    st.Page(pages.segmentation, title="Segmentation laboratory", url_path="segmentation"),
    st.Page(pages.results, title="Results", url_path="results"),
    st.Page(pages.about, title="About and research", url_path="about"),
])
st.sidebar.caption("Research prototype. Not for clinical use.")
nav.run()
