"""Streamlit entry point for the unified inventory workspace."""
import streamlit as st
from workspace import show

st.set_page_config(page_title="Inventory lab · v6.1", page_icon="📦", layout="wide")
show()
