
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# PAGE CONFIGURATION
st.set_page_config(
    page_title="WSN Energy Prediction",
    page_icon="📡",
    layout="wide"
)

st.title("Wireless Sensor Network")
st.subheader("Energy Consumption Prediction Using Machine Learning")

st.write(
    "This project demonstrates how machine learning "
    "can estimate energy consumption in wireless sensor nodes."
) 

# SAMPLE DATASET FOR DEMONSTRATION
np.random.seed(42)

data = pd.DataFrame({
    "Packets_Sent": np.random.randint(50, 500, 200),
    "Packets_Received": np.random.randint(30, 450, 200),
    "Idle_Time": np.random.randint(5, 100, 200),
    "Distance": np.random.randint(5, 100, 200)
})

data["Energy_Consumption"] = (
    data["Packets_Sent"] * 0.015 +
    data["Packets_Received"] * 0.008 +
    data["Idle_Time"] * 0.01 +
    data["Distance"] * 0.025 +
    np.random.normal(0, 0.5, 200)
).clip(lower=0)

# MODEL TRAINING
X = data.drop("Energy_Consumption", axis=1)
y = data["Energy_Consumption"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

# DASHBOARD METRICS
st.divider()
st.header("Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("Total Sensor Records", len(data))
col2.metric("Mean Absolute Error", round(mae, 3))
col3.metric("R² Score", round(r2, 3))

# DATASET DISPLAY
st.divider()
st.header("Sensor Network Dataset")

st.dataframe(data.head(10), use_container_width=True)

# ENERGY CONSUMPTION GRAPH
st.divider()
st.header("Energy Consumption Analysis")

fig, ax = plt.subplots(figsize=(10, 4))

ax.plot(
    range(len(data)),
    data["Energy_Consumption"],
    marker="o",
    markersize=3
)

ax.set_xlabel("Sensor Record")
ax.set_ylabel("Energy Consumption")
ax.set_title("Energy Consumption Across Sensor Records")

ax.grid(True)

st.pyplot(fig)

# FEATURE IMPORTANCE
st.subheader("Feature Importance")

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values()

fig2, ax2 = plt.subplots()

importance.plot(kind="barh", ax=ax2)
ax2.set_xlabel("Importance")
ax2.set_title("Factors Affecting Energy Consumption")

st.pyplot(fig2)

# USER INPUT SECTION
st.divider()
st.header("Predict Energy Consumption")

packets_sent = st.number_input(
    "Packets Sent", min_value=0, value=100
)

packets_received = st.number_input(
    "Packets Received", min_value=0, value=90
)

idle_time = st.number_input(
    "Idle Time", min_value=0, value=20
)

distance = st.number_input(
    "Distance from Base Station", min_value=0, value=30
)

if st.button("Predict Energy Consumption"):

    if packets_received > packets_sent:
        st.error("Received packets cannot exceed sent packets.")

    else:
        input_data = pd.DataFrame([{
            "Packets_Sent": packets_sent,
            "Packets_Received": packets_received,
            "Idle_Time": idle_time,
            "Distance": distance
        }])

        result = model.predict(input_data)[0]

        st.success(
            f"Predicted Energy Consumption: {result:.3f}"
        )

        if result < 5:
            st.info("Low energy consumption")
        elif result < 10:
            st.warning("Moderate energy consumption")
        else:
            st.error("High energy consumption")

# PROJECT METHODOLOGY
st.divider()
st.header("Project Methodology")

st.write("""
1. Data Collection – Collect wireless sensor network information.

2. Data Preprocessing – Prepare the dataset for machine learning.

3. Model Training – Train a Random Forest Regression model.

4. Energy Prediction – Predict energy consumption using sensor inputs.

5. Evaluation – Evaluate the model using MAE and R² score.
""")

st.divider()

st.caption(
    "Wireless Sensor Network Energy Consumption Prediction | Mini Project"
)
