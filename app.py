
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import folium
from streamlit_folium import st_folium
from scipy.signal import butter, filtfilt, periodogram

# Sivun otsikko
st.title("Soveltavan matematiikan ja fysiikan projekti")


st.subheader("Kaavioita ja kuvia alkuun")

# Luetaan kiihtyvyysdata CSV-tiedostosta
acc_df = pd.read_csv("Accelerometer.csv")
 # # Näytetään datan ensimmäiset rivit
st.subheader("Kiihtyvyysdata")
st.write(acc_df.head())

# Piirretään kiihtyvyyden X-, Y- ja Z-komponentit
st.subheader("Kiihtyvyyden komponenttien vertailu")

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(acc_df["Time (s)"], acc_df["X (m/s^2)"], label="X-komponentti")
ax.plot(acc_df["Time (s)"], acc_df["Y (m/s^2)"], label="Y-komponentti")
ax.plot(acc_df["Time (s)"], acc_df["Z (m/s^2)"], label="Z-komponentti")

ax.set_xlabel("Aika (s)")
ax.set_ylabel("Kiihtyvyys (m/s²)")
ax.set_title("Kiihtyvyyden eri komponentit")
ax.grid()
ax.legend()

st.pyplot(fig)

# Näytetään perustelu Z-komponentin valinnalle Streamlitissä
st.write("""
Valitsin tarkempaan analyysiin Z-komponentin, koska siinä
kävelyn ja juoksun aiheuttama kiihtyvyyden vaihtelu näkyi
mielestäni selkeimmin suodatuksen jälkeen.
""")

# from scipy.signal import butter, filtfilt

# Määritetään mittauksen tiedot
T = acc_df["Time (s)"].max() - acc_df["Time (s)"].min()
n = len(acc_df)
f_s = (n - 1) / T
nyq = f_s / 2

# Suodattimen parametrit
order = 3
cutoff = 2.5

# Butterworth-alipäästösuodatin
def butter_lowpass_filter(data, cutoff, fs, nyq, order):
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    y = filtfilt(b, a, data)
    return y

# Suodatetaan Z-komponentti
acc_df["acc_filt"] = butter_lowpass_filter(
    acc_df["Z (m/s^2)"], cutoff, f_s, nyq, order
)

# Piirretään pelkkä suodatettu signaali
st.subheader("Suodatettu Z-komponentti kuvaajalla:")

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(acc_df["Time (s)"], acc_df["acc_filt"], label="Suodatettu Z")

ax.set_xlabel("Aika (s)")
ax.set_ylabel("Kiihtyvyys (m/s²)")
ax.grid()
ax.legend()

st.pyplot(fig)

st.write("""
Alussa kävelen hiljaa ja loppua kohden kiihdytän hölkkään.
""")

st.subheader("Tehospektri ja tehospektritiheys kuvaajat:")


# Lasketaan peräkkäisten arvojen erotus
acc_df["acc_diff"] = acc_df["acc_filt"].diff()

huiput = 0

# Lasketaan huiput erotuksen etumerkin vaihtumisesta
for i in range(len(acc_df) - 1):
    if acc_df["acc_diff"].iloc[i] / acc_df["acc_diff"].iloc[i + 1] < 0:
        huiput += 1

# Lasketaan askelmäärä
askeleet_huiput = int(huiput / 2)





# Fourier-analyysi Z-komponentista

st.subheader("Tehospektri:")

# Valitaan kiihtyvyyssignaali ja aika
# Valitaan suodatettu Z-kiihtyvyyssignaali ja aika
s = acc_df["acc_filt"] - acc_df["acc_filt"].mean()
t = acc_df["Time (s)"]

# Fourier-muunnoksen parametrit
N = len(s)
time_interval = t.max() - t.min()
dt = time_interval / (N - 1)

# Fourier-muunnos ja tehospektri
fourier = np.fft.fft(s, N)
psd = fourier * np.conj(fourier) / N
freq = np.fft.fftfreq(N, dt)

# Valitaan positiiviset taajuudet
L = np.arange(1, int(np.floor(N / 2)), dtype=int)

# Piirretään tehospektri
fig, ax = plt.subplots(figsize=(12, 4))

ax.plot(freq[L], psd[L].real)

ax.set_xlim(0, 10)
ax.set_xlabel("Taajuus (Hz)")
ax.set_ylabel("Teho")
ax.set_title("Kävely & juoksu")
ax.grid()

st.pyplot(fig)


st.subheader("Tehospektritiheys:")

# Tehospektritiheyden laskeminen
fs = 1 / dt

freq_psd, tehospektritiheys = periodogram(
    s,
    fs=fs,
    window="boxcar",
    scaling="density"
)

# Tehospektritiheyden kuvaaja
fig, ax = plt.subplots()

ax.plot(freq_psd, tehospektritiheys)

ax.set_xlim(0, 10)
ax.set_xlabel("Taajuus (Hz)")
ax.set_ylabel("Tehospektritiheys ((m/s²)²/Hz)")
ax.set_title("Tehospektritiheys")


st.pyplot(fig)


st.write("""
Tässä on tehospektrin ja tehospektritiheyden kuvaajat. Ne laskettiin suodatetusta datasta ja molemmissa suurimmat huiput näkyvät noin 2 Hz kohdalla. Mielestäni tämä toimii oikein hyvin.
""")

# Etsitään hallitseva taajuus
f_max = freq[L][psd[L].real == np.max(psd[L].real)][0]

# Lasketaan askelaika ja askelmäärä
T_fourier = 1 / f_max
askeleet_fourier = time_interval * f_max


# Näytetään kaikkien menetelmien askelmäärät
st.subheader("Askelmäärät eri menetelmillä")


st.write("Askelmäärä huippujen määrästä laskettuna:", askeleet_huiput)
st.write("Askelmäärä Fourier-analyysin perusteella:", round(askeleet_fourier))



# Fourier-analyysin tulosten tarkastelu
st.subheader("Tulosten vertailua")

st.write(f"""
Fourier-analyysin perusteella askelmääräksi saatiin
{round(askeleet_fourier)} askelta.

Suodatetun kiihtyvyysdatan huippujen perusteella
askelmääräksi saatiin {askeleet_huiput} askelta.

Menetelmien tulokset ovat hyvin lähellä toisiaan.
""")


# ==========================================
# GPS-DATAN ANALYYSI
# ==========================================


from math import radians, cos, sin, asin, sqrt

st.header("GPS-analyysi")

# Luetaan GPS-data
location_df = pd.read_csv("Location.csv")

# Muutetaan tarvittavat sarakkeet numeerisiksi
gps_columns = [
    "Time (s)",
    "Latitude (°)",
    "Longitude (°)",
    "Velocity (m/s)",
    "Horizontal Accuracy (m)"
]

for column in gps_columns:
    location_df[column] = pd.to_numeric(
        location_df[column], errors="coerce"
    )

# Poistetaan puuttuvat koordinaatit ja epätarkat GPS-havainnot
location_df = location_df.dropna(
    subset=["Time (s)", "Latitude (°)", "Longitude (°)",
            "Horizontal Accuracy (m)"]
)

location_df = location_df[
    location_df["Horizontal Accuracy (m)"] < 6
].copy()

# Järjestetään havainnot aikajärjestykseen
location_df = location_df.sort_values("Time (s)").reset_index(drop=True)

# Tarkistetaan, että GPS-dataa on riittävästi
if len(location_df) < 2:
    st.error("GPS-dataa ei ole riittävästi analyysiin.")
else:

    # Haversinen kaava: kahden GPS-pisteen välinen etäisyys kilometreinä
    def haversine(lon1, lat1, lon2, lat2):
        lon1, lat1, lon2, lat2 = map(
            radians, [lon1, lat1, lon2, lat2]
        )

        dlon = lon2 - lon1
        dlat = lat2 - lat1

        a = (
            sin(dlat / 2) ** 2
            + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
        )

        c = 2 * asin(sqrt(a))
        r = 6371

        return c * r

    # Lasketaan peräkkäisten GPS-pisteiden väliset etäisyydet
    location_df["distance_calc"] = 0.0

    for i in range(1, len(location_df)):

        lon1 = location_df.loc[i - 1, "Longitude (°)"]
        lon2 = location_df.loc[i, "Longitude (°)"]

        lat1 = location_df.loc[i - 1, "Latitude (°)"]
        lat2 = location_df.loc[i, "Latitude (°)"]

        location_df.loc[i, "distance_calc"] = haversine(
            lon1, lat1, lon2, lat2
        )

    # Kokonaismatka kilometreinä
    total_distance_km = location_df["distance_calc"].sum()

    # Muutetaan matka metreiksi
    total_distance_m = total_distance_km * 1000

    # Mittauksen kesto sekunteina
    measurement_time = (
        location_df["Time (s)"].iloc[-1]
        - location_df["Time (s)"].iloc[0]
    )

    # Keskinopeus metreinä sekunnissa
    average_speed = total_distance_m / measurement_time

    # Muutetaan keskinopeus kilometreiksi tunnissa
    average_speed_kmh = average_speed * 3.6

    # Askelpituus lasketaan huippujen perusteella saadusta askelmäärästä
    if askeleet_huiput > 0:
        step_length = total_distance_m / askeleet_huiput
    else:
        step_length = 0

    # ==========================================
    # TULOSTEN ESITTÄMINEN
    # ==========================================

    st.subheader("Mittauksen tulokset")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Kuljettu matka", f"{total_distance_m:.1f} m")
        st.metric("Keskinopeus", f"{average_speed_kmh:.2f} km/h")

    with col2:
        st.metric("Mittauksen kesto", f"{measurement_time:.1f} s")
        st.metric("Askelpituus", f"{step_length:.2f} m")

    # ==========================================
    # MATKAN KERTYMINEN
    # ==========================================

    location_df["total_distance"] = (
        location_df["distance_calc"].cumsum() * 1000
    )

    st.subheader("Muutamia kaavioita GPS-datasta:")

    st.subheader("Kuljetun matkan kertyminen")

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        location_df["Time (s)"],
        location_df["total_distance"]
    )

    ax.set_xlabel("Aika (s)")
    ax.set_ylabel("Matka (m)")
    ax.grid()

    st.pyplot(fig)

    # ==========================================
    # GPS-NOPEUS
    # ==========================================

    st.subheader("GPS-nopeus mittauksen aikana")

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        location_df["Time (s)"],
        location_df["Velocity (m/s)"]
    )

    ax.set_xlabel("Aika (s)")
    ax.set_ylabel("Nopeus (m/s)")
    ax.grid()

    st.pyplot(fig)

    # ==========================================
    # REITTIKARTTA
    # ==========================================

    st.subheader("Kuljettu reitti kartalla")

    # Kartan keskipiste
    latitude_center = location_df["Latitude (°)"].mean()
    longitude_center = location_df["Longitude (°)"].mean()

    my_map = folium.Map(
        location=[latitude_center, longitude_center],
        zoom_start=16
    )

    # Piirretään reitti
    route = location_df[
        ["Latitude (°)", "Longitude (°)"]
    ].values.tolist()

    folium.PolyLine(
        route,
        color="blue",
        weight=4,
        opacity=0.8
    ).add_to(my_map)

    # Lähtöpiste
    folium.Marker(
        route[0],
        popup="Lähtöpiste",
        tooltip="Lähtö"
    ).add_to(my_map)

    # Päätepiste
    folium.Marker(
        route[-1],
        popup="Päätepiste",
        tooltip="Maali"
    ).add_to(my_map)

    st_folium(my_map, width=900, height=500)
