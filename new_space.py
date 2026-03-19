import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sb

# --- Load your CSVs ---
 air _ df = pd.read_csv(air_quality_dataset.csv)
astro_df = pd.read_csv("Missiondata_train.csv)
state_df = pd.read_cvs("Statedata_train.csv")
                     

# --- Train dummy models ---
astro_features = ["stress_level","sleep_quality","anomaly_score"]
astro_df["health_level"] = np.random.randint(0,3,len(astro_df))
astro_model = RandomForestClassifier()
astro_model.fit(astro_df[astro_features], astro_df["health_level"])

env_features = ["co2","temperature","o2","radiation","battery_level"]
env_df["env_level"] = np.random.randint(0,3,len(env_df))
env_model = RandomForestClassifier()
env_model.fit(env_df[env_features], env_df["env_level"])

# --- Sidebar inputs ---
st.sidebar.header("Environment Controls")
co2 = st.sidebar.slider("CO2", int(env_df.co2.min()), int(env_df.co2.max()), int(env_df.co2.mean()))
temp = st.sidebar.slider("Temperature", int(env_df.temperature.min()), int(env_df.temperature.max()), int(env_df.temperature.mean()))
o2 = st.sidebar.slider("Oxygen", float(env_df.o2.min()), float(env_df.o2.max()), float(env_df.o2.mean()))
rad = st.sidebar.slider("Radiation", float(env_df.radiation.min()), float(env_df.radiation.max()), float(env_df.radiation.mean()))
battery = st.sidebar.slider("Battery", int(env_df.battery_level.min()), int(env_df.battery_level.max()), int(env_df.battery_level.mean()))

st.sidebar.header("Astronaut Controls")
stress = st.sidebar.slider("Stress", int(astro_df.stress_level.min()), int(astro_df.stress_level.max()), int(astro_df.stress_level.mean()))
sleep = st.sidebar.slider("Sleep", float(astro_df.sleep_quality.min()), float(astro_df.sleep_quality.max()), float(astro_df.sleep_quality.mean()))
anomaly_score = st.sidebar.slider("Anomaly Score", float(astro_df.anomaly_score.min()), float(astro_df.anomaly_score.max()), float(astro_df.anomaly_score.mean()))

# --- Make predictions ---
env_pred = env_model.predict([[co2,temp,o2,rad,battery]])[0]
astro_pred = astro_model.predict([[stress,sleep,anomaly_score]])[0]

# --- Display statuses ---
st.subheader("Environment Status")
st.write(["Safe ✅","Warning ⚠️","Critical 🚨"][env_pred])

st.subheader("Astronaut Status")
st.write(["Healthy ✅","Warning ⚠️","Critical 🚨"][astro_pred])

# --- Interactive plots ---
st.subheader("Environment CO2 vs Radiation")
fig, ax = plt.subplots()
sb.scatterplot(data=env_df, x="co2", y="radiation", hue="env_level", palette="viridis", ax=ax)
st.pyplot(fig)

st.subheader("Astronaut Stress vs Sleep")
fig2, ax2 = plt.subplots()
sb.scatterplot(data=astro_df, x="stress_level", y="sleep_quality", hue="health_level", palette="coolwarm", ax=ax2)
st.pyplot(fig2)