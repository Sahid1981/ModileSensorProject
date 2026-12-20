import streamlit as st
import pandas as pd
import numpy as np
import folium
from scipy.signal import butter, filtfilt
from streamlit_folium import st_folium

#======Settings======

BASE = "./"
COMPONENT = 'Linear Acceleration y (m/s^2)'
DATASETS = {"2+2+2 measurement": "measurement", "Dog walk": "dogwalk"}

#======Functions======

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

def count_steps(filtered):
    signs = np.sign(filtered)
    changes = np.diff(signs)
    crossing = np.sum(changes != 0)
    steps = crossing / 2

    return steps

def fourier_analysis(data, n, T):
    fourier = (np.fft.fft(data, n))
    psd = (fourier * np.conj(fourier) / n).real
    dt = T / n
    freq = np.fft.fftfreq(n, dt)
    L = np.arange(1, int(n/2))
    f_max = freq[L][np.argmax(psd[L])]

    return freq[L], psd[L], f_max

#====== Select Dataset ======

st.title("phone sensors vs polar sensors")
measurement = st.selectbox("Choose data", list(DATASETS.keys()))
acc, loc, polar, polar_sum = read_data(DATASETS[measurement])

#====== Range, Filtering and Calculations ======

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
filtered_df = pd.DataFrame({'Time (s)': t, f'Filtered {COMPONENT}': filtered})
steps = count_steps(filtered)
freq, psd, f_max = fourier_analysis(data, n, T)
power = pd.DataFrame({'Frequency (Hz)': freq, 'Power': psd})
power = power[power['Frequency (Hz)'] < 15] 
steps_fourier = f_max * T


#====== View ======

st.write("Steps (filtered):", f"{steps:.0f}")
st.write("Steps (Fourier):", f"{steps_fourier:.0f}")
st.info("I chose **y-axis** because my phone was in my chest pocket in upright position. **Y-axis** was also the clearest in the data")
st.subheader("Acceleration (raw)")
st.line_chart(acc.iloc[::10], x='Time (s)', y=[COMPONENT])
st.subheader("Acceleration (filtered)")
st.line_chart(filtered_df[::10], x='Time (s)', y=f'Filtered {COMPONENT}')
st.subheader("Power spectral density")
st.line_chart(power, x='Frequency (Hz)', y='Power')
