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

def filter_data(data, cutoff, fs, order, btype):
    nyq = fs / 2
    b, a = butter(order, cutoff / nyq, btype=btype, analog=False)
    
    return filtfilt(b, a, data)
    

st.title("phone sensors vs polar sensors")
datasets = {"2+2+2 measurement": "measurement", "Dog walk": "dogwalk"}
measurement = st.selectbox("Choose data", list(datasets.keys()))
acc, loc, polar, polar_sum = read_data(datasets[measurement])


st.info("I chose **y-axis** because my phone was in my chest pocket in upright position. **Y-axis** was also the clearest in the data")

start, end = st.slider("Select time range (s)", min_value=acc['Time (s)'].min(), max_value=acc['Time (s)'].max(), value=(acc['Time (s)'].min(), acc['Time (s)'].max()))
acc=acc[(acc['Time (s)'] > start) & (acc['Time (s)'] < end)].reset_index(drop=True)
loc=loc[(loc['Time (s)'] > start) & (loc['Time (s)'] < end)].reset_index(drop=True)
t = acc['Time (s)'].values
data = acc[COMPONENT].values
T = acc['Time (s)'].max() - acc['Time (s)'].min()
n = len(data) 
fs = n / T
filtered = filter_data(data, 3, fs, 3, 'low')
filtered = filter_data(filtered, 0.5, fs, 3, 'high')
st.write(fs)
st.line_chart(acc.iloc[::10], x='Time (s)', y=[COMPONENT])
st.subheader("Filtered")
filtered_df = pd.DataFrame({'Time (s)': acc['Time (s)'], f'Filtered {COMPONENT}': filtered})
st.line_chart(filtered_df[::10], x='Time (s)', y=f'Filtered {COMPONENT}')
signs = np.sign(filtered)
changes = np.diff(signs)
crossing = np.sum(changes != 0)
steps = crossing / 2

st.write("Steps (filtered):", steps)

fourier = (np.fft.fft(data, n)).real
psd = (fourier * np.conj(fourier) / n).real
dt = T / n
freq = np.fft.fftfreq(n, dt)
L = np.arange(1, int(n/2))
f_max = freq[L][np.argmax(psd[L])]
steps_fourier = f_max * T

power = pd.DataFrame({'Frequency': freq[L], 'Power': psd[L]})
power = power[power['Freque']] <10
st.subheader("Power")
st.line_chart(power, x='Frequency', y='Power')
