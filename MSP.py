import streamlit as st
import pandas as pd
import numpy as np
import folium
from scipy.signal import butter, filtfilt
from streamlit_folium import st_folium

BASE = "./"
COMPONENT = 'Linear Acceleration y (m/s^2)'

@st.cache_data
def read_data(folder):
    acc = pd.read_csv(f"{BASE}{folder}/Linear Acceleration.csv")
    loc = pd.read_csv(f"{BASE}{folder}/Location.csv")
    polar = pd.read_csv(f"{BASE}{folder}/Polar.csv", skiprows=2)
    polar_sum = pd.read_csv(f"{BASE}{folder}/Polar.csv", nrows=1)
    polar['Time (s)'] = pd.to_timedelta(polar['Time']).dt.total_seconds()

    return acc, loc, polar, polar_sum

st.title("phone sensors vs polar sensors")
datasets = {"2+2+2 measurement": "measurement", "Dog walk": "dogwalk"}
measurement = st.selectbox("Choose data", list(datasets.keys()))
acc, loc, polar, polar_sum = read_data(datasets[measurement])


st.info("I chose **y-axis** because my phone was in my chest pocket in upright position. **Y-axis** was also the clearest in the data")

start, end = st.slider("Select time range (s)", min_value=acc['Time (s)'].min(), max_value=acc['Time (s)'].max(), value=(acc['Time (s)'].min(), acc['Time (s)'].max()))
acc=acc[(acc['Time (s)'] > start) & (acc['Time (s)'] < end)].reset_index(drop=True)
loc=loc[(loc['Time (s)'] > start) & (loc['Time (s)'] < end)].reset_index(drop=True)
st.line_chart(acc.iloc[::10], x='Time (s)', y=[COMPONENT])
