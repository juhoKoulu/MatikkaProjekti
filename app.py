from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import folium
from scipy.signal import butter, filtfilt
from streamlit_folium import st_folium


st.set_page_config(page_title="Kävelymittauksen analyysi", layout="wide")
st.title("Kävelymittauksen analyysi")


def haversine(lat1, lon1, lat2, lon2):
    sade = 6371000
    lat1, lon1, lat2, lon2 = np.radians([lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * sade * np.arcsin(np.sqrt(a))


def suodata(data, fs, alaraja, ylaraja):
    nyq = fs / 2
    rajat = [alaraja / nyq, ylaraja / nyq]
    b, a = butter(3, rajat, btype="bandpass")
    return filtfilt(b, a, data)

peruspolku = Path(__file__).parent / "data"

kiihtyvyys = pd.read_csv("https://raw.githubusercontent.com/juhoKoulu/MatikkaProjekti/refs/heads/master/data/Linear%20Acceleration.csv")
sijainti = pd.read_csv("https://raw.githubusercontent.com/juhoKoulu/MatikkaProjekti/refs/heads/master/data/Location.csv")

aika_sarake = "Time (s)"
komponentit = [
    "Linear Acceleration x (m/s^2)",
    "Linear Acceleration y (m/s^2)",
    "Linear Acceleration z (m/s^2)",
]
sijainti_sarakkeet = ["Latitude (°)", "Longitude (°)", "Horizontal Accuracy (m)"]

dt = kiihtyvyys[aika_sarake].diff().median()
fs = 1 / dt # Näytteenottotaajuus
mittauksen_alku = kiihtyvyys[aika_sarake].min()
kiihtyvyys[aika_sarake] = kiihtyvyys[aika_sarake] - mittauksen_alku

gps_tarkkuus = 6
ylataajuus = min(3.5, fs * 0.45)

suodatettu_data = pd.DataFrame()
suodatettu_data[aika_sarake] = kiihtyvyys[aika_sarake].to_numpy()

suodatettu_data["Linear Acceleration x (m/s^2)"] = suodata(
    kiihtyvyys["Linear Acceleration x (m/s^2)"].to_numpy(), fs, 0.6, ylataajuus
)

suodatettu_data["Linear Acceleration y (m/s^2)"] = suodata(
    kiihtyvyys["Linear Acceleration y (m/s^2)"].to_numpy(), fs, 0.6, ylataajuus
)

suodatettu_data["Linear Acceleration z (m/s^2)"] = suodata(
    kiihtyvyys["Linear Acceleration z (m/s^2)"].to_numpy(), fs, 0.6, ylataajuus
)

signaali = suodatettu_data["Linear Acceleration y (m/s^2)"].to_numpy()
aika = suodatettu_data[aika_sarake].to_numpy()
kesto = aika[-1] - aika[0]

suodatettu_data["acc_diff"] = suodatettu_data["Linear Acceleration y (m/s^2)"].diff()
nollat_ylitykset = 0
huiput = 0
huippuindeksit = []

for i in range(len(signaali) - 1):
    if suodatettu_data["acc_diff"].iloc[i] * suodatettu_data["acc_diff"].iloc[i + 1] < 0:
        huiput += 1
        huippuindeksit.append(i + 1)
    if signaali[i] * signaali[i + 1] < 0:
        nollat_ylitykset += 1

askelmaara_huipuista = int(huiput / 2)
askelmaara_nollanylityksista = int(nollat_ylitykset / 2)

N = len(signaali)
time_interval = np.max(aika) - np.min(aika)
dt_fourier = time_interval / (N - 1)
fourier = np.fft.fft(signaali, N)
psd = fourier * np.conj(fourier) / N
freq = np.fft.fftfreq(N, dt_fourier)
L = np.arange(1, np.floor(N / 2), dtype="int")

freq_pos = freq[L]
psd_pos = psd[L].real
kelvolliset = (freq_pos >= 0.6) & (freq_pos <= ylataajuus)
f_max = freq[L][psd[L].real == np.max(psd[L].real)]

hallitseva_taajuus = float(f_max[0])
askelmaara_fourier = time_interval * hallitseva_taajuus

sijainti["Aika (s) mittauksen alusta"] = sijainti[aika_sarake] - mittauksen_alku
sijainti = sijainti[sijainti["Horizontal Accuracy (m)"] < gps_tarkkuus].copy()
lat = sijainti["Latitude (°)"].to_numpy()
lon = sijainti["Longitude (°)"].to_numpy()
gps_aika = sijainti["Aika (s) mittauksen alusta"].to_numpy()
matka_osat = haversine(lat[:-1], lon[:-1], lat[1:], lon[1:])
aikaerot = np.diff(gps_aika)
nopeudet = matka_osat / aikaerot
kelvollinen_osuus = (aikaerot > 0) & (nopeudet < 8)
matka = float(np.sum(matka_osat[kelvollinen_osuus]))
gps_kesto = float(np.sum(aikaerot[kelvollinen_osuus]))
keskinopeus = matka / gps_kesto if gps_kesto > 0 else np.nan

askelpituus = matka / askelmaara_huipuista if askelmaara_huipuista > 0 else np.nan

st.subheader("Tulokset")
mittarit = st.columns(6)
mittarit[0].metric("Askeleet, huipuista", f"{askelmaara_huipuista:d}")
mittarit[1].metric(
    "Askeleet, Fourier", f"{askelmaara_fourier:.0f}" if np.isfinite(askelmaara_fourier) else "Ei saatavilla"
)
mittarit[2].metric("Askeleet, nollan ylityksistä", f"{askelmaara_nollanylityksista:d}")
mittarit[3].metric("Keskinopeus", f"{keskinopeus:.2f} m/s" if np.isfinite(keskinopeus) else "Ei saatavilla")
mittarit[4].metric("Kuljettu matka", f"{matka:.0f} m" if np.isfinite(matka) else "Ei saatavilla")
mittarit[5].metric("Askelpituus", f"{askelpituus:.2f} m" if np.isfinite(askelpituus) else "Ei saatavilla")

st.caption(
    f"Näytteenottotaajuus {fs:.1f} Hz. Huippulaskenta laskee sekä minimit että maksimit ja jakaa niiden määrän kahdella. "
    "Fourier-arvio olettaa koko jakson ajan vakion askeltiheyden."
)

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(aika, signaali, linewidth=0.5, label="Suodatettu kiihtyvyys")
ax.plot(aika[huippuindeksit], signaali[huippuindeksit], "ro", markersize=2, label="Huiput ja pohjat")
ax.set(title="Suodatettu kiihtyvyys ja askelhuiput", xlabel="Aika (s)", ylabel="Kiihtyvyys (m/s²)")
ax.grid(True)
ax.legend()
st.pyplot(fig, clear_figure=True)

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(freq_pos, psd_pos, linewidth=0.7)
tehoalue = psd_pos[kelvolliset]
taajuusalue = freq_pos[kelvolliset]
merkittavat = tehoalue >= np.max(tehoalue) * 0.04
if np.any(merkittavat):
    alin_taajuus = max(0, taajuusalue[merkittavat].min() - 0.15)
    ylin_taajuus = min(fs / 2, taajuusalue[merkittavat].max() + 0.15)
    ax.set_xlim(alin_taajuus, ylin_taajuus)
ax.set(title="Kiihtyvyyden tehospektri", xlabel="Taajuus (Hz)", ylabel="Teho")
ax.grid(True)
st.pyplot(fig, clear_figure=True)

st.subheader("GPS-reitti")
lat = sijainti["Latitude (°)"].to_numpy()
lon = sijainti["Longitude (°)"].to_numpy()
keskipiste = [lat.mean(), lon.mean()]
my_map = folium.Map(location=keskipiste, zoom_start=15)
folium.PolyLine(
    list(zip(lat, lon)), color="blue", weight=3.5, opacity=1
).add_to(my_map)
st_folium(my_map, width=900, height=450)