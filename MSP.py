import streamlit as st
import pandas as pd
import numpy as np
import folium
from scipy.signal import butter, filtfilt
from streamlit_folium import st_folium

#======Settings======

BASE = "https://raw.githubusercontent.com/Sahid1981/ModileSensorProject/main/"
COMPONENT = 'Linear Acceleration y (m/s^2)'
DATASETS = {"2+2+2 measurement": "measurement", "Dog walk": "dogwalk"}
LAT = 'Latitude (°)'
LON = 'Longitude (°)'

#======Functions======

@st.cache_data
def read_data(folder):
    acc = pd.read_csv(f"{BASE}{folder}/Linear_Acceleration.csv")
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

def trim_time(df, start, end):
    df=df[(df['Time (s)'] > start) & (df['Time (s)'] < end)].reset_index(drop=True)

    return df

def gps_distance(loc):
    lat = np.radians(loc[LAT].values)
    lon = np.radians(loc[LON].values)
    dlat = np.diff(lat)
    dlon = np.diff(lon)
    a = np.sin(dlat/2)**2 + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(dlon/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    dist_one = 6371000 * c
    dist = np.sum(dist_one)

    return dist

def draw_map(loc):
    lat_mean = loc[LAT].mean()
    lon_mean = loc[LON].mean()
    m = folium.Map(location=[lat_mean, lon_mean], zoom_start=15)
    folium.PolyLine(loc[[LAT, LON]].values, color='blue', weight=3.5).add_to(m)
    folium.CircleMarker(loc[[LAT, LON]].iloc[0].tolist(), popup="Start", radius=8, color='green', fill=True, fill_opacity=1).add_to(m)
    folium.CircleMarker(loc[[LAT, LON]].iloc[-1].tolist(), popup="End", radius=8, color='red', fill=True, fill_opacity=1).add_to(m)

    return m


#====== Select Dataset ======

st.title("phone sensors vs polar sensors")
measurement = st.selectbox("Choose data", list(DATASETS.keys()))
acc, loc, polar, polar_sum = read_data(DATASETS[measurement])

#====== Range, Filtering and Calculations ======

start, end = st.slider("Select time range (s)", min_value=acc['Time (s)'].min(), max_value=acc['Time (s)'].max(), value=(acc['Time (s)'].min(), acc['Time (s)'].max()))
acc = trim_time(acc, start, end)
loc = trim_time(loc, start, end)
loc=loc[(loc['Horizontal Accuracy (m)'] < 10)].reset_index(drop=True)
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
distance = gps_distance(loc)
T_gps = loc['Time (s)'].max() - loc['Time (s)'].min()
avr_speed = (distance / T_gps)
step_len = distance / steps


#====== View ======

st.write("Steps (filtered): ", f"{steps:.0f}")
st.write("Steps (Fourier): ", f"{steps_fourier:.0f}")
st.write("Distance: ", f"{distance/1000:.2f} km")
st.write("Average speed: ", f"{avr_speed*3.6:.1f} km/h")
st.write("Step length: ", f"{step_len*100:.0f} cm")
st.subheader("Map")
st_folium(draw_map(loc), width=900, height=600)
st.subheader("Acceleration (raw)")
st.info("I chose **y-axis** because my phone was in my chest pocket in upright position. **Y-axis** was also the clearest in the data")
st.line_chart(acc.iloc[::10], x='Time (s)', y=[COMPONENT])
st.subheader("Acceleration (filtered)")
st.line_chart(filtered_df[::10], x='Time (s)', y=f'Filtered {COMPONENT}')
st.subheader("Power spectral density")
st.line_chart(power, x='Frequency (Hz)', y='Power')