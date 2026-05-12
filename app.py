import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


st.set_page_config(
    page_title="Агент прогнозування генерації СЕС",
    page_icon="☀️",
    layout="wide",
)


FEATURES = [
    "shortwave_radiation",
    "temperature_2m",
    "cloud_cover",
    "wind_speed_10m",
    "relative_humidity_2m",
    "hour",
    "dayofyear",
]


def pv_power_kw(radiation, temperature, cloud_cover, capacity_kw, system_loss):
    """Synthetic PV target for demonstration when real inverter data is absent."""
    irradiance_factor = np.maximum(radiation, 0) / 1000
    temp_factor = 1 - 0.004 * np.maximum(temperature - 25, 0)
    cloud_factor = 1 - 0.002 * np.maximum(cloud_cover - 20, 0)
    power = capacity_kw * irradiance_factor * temp_factor * cloud_factor
    return np.maximum(power * (1 - system_loss / 100), 0)


@st.cache_data(show_spinner=False)
def fetch_weather(latitude, longitude, start, end):
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(
            [
                "temperature_2m",
                "relative_humidity_2m",
                "cloud_cover",
                "wind_speed_10m",
                "shortwave_radiation",
            ]
        ),
        "timezone": "auto",
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    hourly = response.json()["hourly"]
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    return df


def add_features(df, capacity_kw, system_loss):
    data = df.copy()
    data["hour"] = data["time"].dt.hour
    data["dayofyear"] = data["time"].dt.dayofyear
    if "pv_generation_kw" not in data.columns:
        data["pv_generation_kw"] = pv_power_kw(
            data["shortwave_radiation"],
            data["temperature_2m"],
            data["cloud_cover"],
            capacity_kw,
            system_loss,
        )
    return data.dropna(subset=FEATURES + ["pv_generation_kw"])


def train_regression(data, model_name):
    x = data[FEATURES]
    y = data["pv_generation_kw"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, shuffle=False
    )
    model = (
        RandomForestRegressor(n_estimators=180, random_state=42, min_samples_leaf=2)
        if model_name == "Random Forest Regression"
        else LinearRegression()
    )
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    metrics = {
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": math.sqrt(mean_squared_error(y_test, pred)),
        "R2": r2_score(y_test, pred),
    }
    result = x_test.copy()
    result["time"] = data.loc[x_test.index, "time"]
    result["fact_kw"] = y_test.values
    result["forecast_kw"] = np.maximum(pred, 0)
    return model, result, metrics


def train_lstm(data, sequence_len=24, epochs=8):
    try:
        from tensorflow.keras.layers import LSTM, Dense
        from tensorflow.keras.models import Sequential
    except Exception as exc:
        raise RuntimeError(
            "Для LSTM встановіть TensorFlow: pip install tensorflow"
        ) from exc

    scaler_x = MinMaxScaler()
    scaler_y = MinMaxScaler()
    x_scaled = scaler_x.fit_transform(data[FEATURES])
    y_scaled = scaler_y.fit_transform(data[["pv_generation_kw"]])
    xs, ys = [], []
    for i in range(sequence_len, len(data)):
        xs.append(x_scaled[i - sequence_len : i])
        ys.append(y_scaled[i])
    xs, ys = np.array(xs), np.array(ys)
    split = int(len(xs) * 0.8)
    model = Sequential(
        [
            LSTM(48, activation="tanh", input_shape=(sequence_len, len(FEATURES))),
            Dense(24, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    model.fit(xs[:split], ys[:split], epochs=epochs, batch_size=32, verbose=0)
    pred_scaled = model.predict(xs[split:], verbose=0)
    pred = scaler_y.inverse_transform(pred_scaled).ravel()
    fact = scaler_y.inverse_transform(ys[split:]).ravel()
    times = data["time"].iloc[sequence_len + split :].reset_index(drop=True)
    result = pd.DataFrame({"time": times, "fact_kw": fact, "forecast_kw": np.maximum(pred, 0)})
    metrics = {
        "MAE": mean_absolute_error(fact, pred),
        "RMSE": math.sqrt(mean_squared_error(fact, pred)),
        "R2": r2_score(fact, pred),
    }
    return model, result, metrics


st.title("Агент прогнозування генерації сонячної електростанції")
st.caption("Варіант 8: прогноз виробітку СЕС на основі погодних API та ML-моделей")

with st.sidebar:
    st.header("Параметри агента")
    latitude = st.number_input("Широта", value=50.45, format="%.4f")
    longitude = st.number_input("Довгота", value=30.52, format="%.4f")
    capacity_kw = st.slider("Потужність СЕС, кВт", 1, 500, 30)
    system_loss = st.slider("Втрати системи, %", 0, 35, 14)
    days = st.slider("Глибина історії, днів", 14, 180, 60)
    model_name = st.selectbox(
        "Метод прогнозування",
        ["Random Forest Regression", "Linear Regression", "LSTM"],
    )
    uploaded = st.file_uploader("CSV з реальними даними СЕС", type=["csv"])

end_date = date.today() - timedelta(days=5)
start_date = end_date - timedelta(days=days)

try:
    if uploaded:
        raw = pd.read_csv(uploaded)
        raw["time"] = pd.to_datetime(raw["time"])
    else:
        raw = fetch_weather(latitude, longitude, start_date, end_date)

    data = add_features(raw, capacity_kw, system_loss)

    st.subheader("Дані")
    st.dataframe(data.tail(48), use_container_width=True)

    if model_name == "LSTM":
        _, forecast, metrics = train_lstm(data)
    else:
        _, forecast, metrics = train_regression(data, model_name)

    c1, c2, c3 = st.columns(3)
    c1.metric("MAE, кВт", f"{metrics['MAE']:.2f}")
    c2.metric("RMSE, кВт", f"{metrics['RMSE']:.2f}")
    c3.metric("R²", f"{metrics['R2']:.3f}")

    st.subheader("Факт проти прогнозу")
    chart = forecast.set_index("time")[["fact_kw", "forecast_kw"]]
    st.line_chart(chart, use_container_width=True)

    daily = forecast.copy()
    daily["date"] = daily["time"].dt.date
    daily_energy = daily.groupby("date")[["fact_kw", "forecast_kw"]].sum()
    st.subheader("Добова енергія, кВт·год")
    st.bar_chart(daily_energy, use_container_width=True)

    st.download_button(
        "Завантажити прогноз CSV",
        forecast.to_csv(index=False).encode("utf-8"),
        "ses_forecast.csv",
        "text/csv",
    )
except Exception as exc:
    st.error(f"Не вдалося виконати прогноз: {exc}")
    st.info("Перевірте інтернет для погодного API або завантажте CSV з потрібними колонками.")
