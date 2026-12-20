import streamlit as st
import pandas as pd
import numpy as np
import folium
from scipy.signal import butter, filtfilt
from streamlit_folium import st_folium


#======Settings======
st.set_page_config(layout="wide")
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
    polar_gps = pd.read_xml(f"{BASE}{folder}/Polar.gpx", xpath ='.//gpx:trkpt', namespaces={'gpx': 'http://www.topografix.com/GPX/1/1'}, parser='etree')
    polar_gps = polar_gps.rename(columns={'lat': LAT, 'lon': LON})
    polar_gps['Time (s)'] = (pd.to_datetime(polar_gps['time']) - pd.to_datetime(polar_gps['time']).iloc[0]).dt.total_seconds()

    return acc, loc, polar, polar_sum, polar_gps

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

def polar_analysis(polar):
    p_steps = polar['Cadence'].sum() / 60 * 2
    p_distance = polar['Distances (m)'].max() - polar['Distances (m)'].min()
    p_time = polar['Time (s)'].max() - polar['Time (s)'].min()
    p_speed = p_distance / p_time
    p_step_len = p_distance / p_steps
    p_cadence = polar['Cadence'].mean() * 2

    return p_steps, p_distance, p_speed, p_step_len, p_cadence

#====== Select Dataset ======

st.markdown("<div style='text-align: center'><h1>Phone sensors vs Polar sensors<h1/></div>", unsafe_allow_html=True)
measurement = st.selectbox("Choose data", list(DATASETS.keys()))
acc, loc, polar, polar_sum , polar_gps = read_data(DATASETS[measurement])

#====== Range, Filtering and Calculations ======

start, end = st.slider("Select time range (s)", min_value=acc['Time (s)'].min(), max_value=acc['Time (s)'].max(), value=(acc['Time (s)'].min(), acc['Time (s)'].max()))
acc = trim_time(acc, start, end)
loc = trim_time(loc, start, end)
polar_gps = trim_time(polar_gps, start, end)
polar = trim_time(polar, start, end)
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
diff_pct = (steps_fourier - steps) / steps * 100
p_steps, p_distance, p_speed, p_step_len, p_cadence = polar_analysis(polar)

#====== View ======

st.markdown("<div style='text-align: center'><h2>Results</h2></div>", unsafe_allow_html=True)
phone, polar_col =st.columns(2)
phone.header("**Phone (Phyphox)**")
polar_col.header("**Polar**")
col1, col2 = phone.columns(2) 
col3, col4= polar_col.columns(2)
phone.markdown("**Phone (Phyphox)**")
col1.metric("Steps (filtered)", f"{steps:.0f}", help="Zero crossings of the low/high-pass filtered y-acceleration divided by 2")
col1.metric("Steps (Fourier)", f"{steps_fourier:.0f}", help="Dominant frequency x duration")
col2.metric("Distance", f"{distance/1000:.2f} km")
col2.metric("Average speed", f"{avr_speed*3.6:.1f} km/h")
col2.metric("Step length", f"{step_len*100:.0f} cm", help="GPS distance / steps (filtered)")
polar_col.markdown("**Polar**")
col3.metric("Steps", f"{p_steps:.0f}", help="Sum of Polar cadence (single foot) / 60 x 2")
col3.metric("Average cadence", f"{p_cadence:.0f} steps/min", help="Mean of Polar cadence x 2 (both feet)")
col4.metric("Distance", f"{p_distance/1000:.2f} km")
col4.metric("Average speed", f"{p_speed*3.6:.1f} km/h")
col4.metric("Step length", f"{p_step_len*100:.0f} cm", help="Polar distance / Polar steps")
phone.info(f"The methods differ by {diff_pct:.1f} %. The Fourier method uses one dominant step frequency ({f_max:.2f} Hz) for the whole time range, so it works best when the pace is constant. The more the pace varies, the larger the difference. The filtered method counts each step individually.")
st.divider()
st.markdown("<div style='text-align: center'><h2>Map</h2></div>", unsafe_allow_html=True)
left, right = st.columns(2)
with left:
    st_folium(draw_map(loc), use_container_width=True, height=600, key="phone_map")
    st.subheader("Phone: Acceleration (raw)")
    st.info("I chose **y-axis** because my phone was in my chest pocket in upright position. **Y-axis** was also the clearest in the data")
    st.line_chart(acc.iloc[::10], x='Time (s)', y=[COMPONENT])
    st.subheader("Phone: Acceleration (filtered)")
    st.line_chart(filtered_df[::10], x='Time (s)', y=f'Filtered {COMPONENT}')
    st.subheader("Phone: Power spectral density")
    st.line_chart(power, x='Frequency (Hz)', y='Power')
with right:
    st_folium(draw_map(polar_gps), use_container_width=True, height=600, key="polar_map")
    st.subheader("Polar: Speed")
    st.line_chart(polar, x='Time (s)', y='Speed (km/h)')
    st.subheader("Polar: Cadence (single foot, steps/min)")
    st.line_chart(polar, x='Time (s)', y='Cadence')