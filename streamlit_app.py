"""CiteSure: a research-paper assistant that must cite every claim,
plus the eval system that tells you when it is wrong.

Run locally with:  make run   (or: streamlit run streamlit_app.py)
"""

import streamlit as st

st.set_page_config(page_title="CiteSure", page_icon="📚", layout="wide")

pages = {
    "Use it": [
        st.Page("ui/page_ask.py", title="Ask CiteSure", icon="💬", default=True),
    ],
    "Understand it": [
        st.Page("ui/page_how_it_works.py", title="How it works", icon="🧭"),
        st.Page("ui/page_trace.py", title="Trace a run", icon="🔎"),
    ],
    "Evaluate it": [
        st.Page("ui/page_golden.py", title="Golden dataset", icon="🥇"),
        st.Page("ui/page_evals.py", title="Evals and the gate", icon="🧪"),
    ],
    "Ship it": [
        st.Page("ui/page_go_live.py", title="Go live and monitor", icon="🚀"),
    ],
}

st.navigation(pages).run()
