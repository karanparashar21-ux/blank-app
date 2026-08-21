import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
import streamlit as st
import ta
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential
import yfinance as yf

# Page Configuration
st.set_page_config(
    page_title="Ultra Advanced Nifty 50 AI Engine", layout="wide"
)
st.title("🚀 Nifty 50 Full-Stack AI Prediction & Analytics Terminal")


# 1. Real-time Data Loading & Feature Engineering
@st.cache_data(ttl=300)
def load_data():
    df = yf.download("^NSEI", period="2y", interval="1d")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Technical Indicators Setup
    df["RSI"] = ta.momentum.rsi(df["Close"], window=14)
    df["MACD"] = ta.trend.macd_diff(df["Close"])
    df["SMA_20"] = ta.trend.sma_indicator(df["Close"], window=20)
    df["EMA_50"] = ta.trend.ema_indicator(df["Close"], window=50)

    # Bollinger Bands
    bb = ta.volatility.BollingerBands(df["Close"])
    df["BB_High"] = bb.bollinger_hband()
    df["BB_Low"] = bb.bollinger_lband()

    return df.dropna()


df = load_data()

# 2. LSTM Deep Learning Pipeline
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(df[["Close"]].values)

X_data, y_data = [], []
time_steps = 60

for i in range(time_steps, len(scaled_data)):
    X_data.append(scaled_data[i - time_steps : i, 0])
    y_data.append(scaled_data[i, 0])

X_data, y_data = np.array(X_data), np.array(y_data)
X_data = np.reshape(X_data, (X_data.shape[0], X_data.shape[1], 1))


@st.cache_resource
def train_lstm_model():
    model = Sequential([
        LSTM(
            units=50, return_sequences=True, input_shape=(X_data.shape[1], 1)
        ),
        Dropout(0.2),
        LSTM(units=50, return_sequences=False),
        Dropout(0.2),
        Dense(units=1),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    model.fit(X_data, y_data, epochs=10, batch_size=32, verbose=0)
    return model


model = train_lstm_model()

# 3. Predict Next Session Price
last_60_days = scaled_data[-60:]
X_test = np.array([last_60_days])
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

pred_price = model.predict(X_test)
pred_price = scaler.inverse_transform(pred_price)[0][0]

current_price = df["Close"].iloc[-1]
price_diff = pred_price - current_price
percent_change = (price_diff / current_price) * 100

# 4. Top Metrics Display
c1, c2, c3, c4 = st.columns(4)
c1.metric("Current Market Price", f"₹{current_price:.2f}")
c2.metric("LSTM Forecast Target", f"₹{pred_price:.2f}", f"{percent_change:.2f}%")
c3.metric("RSI (14 Momentum)", f"{df['RSI'].iloc[-1]:.2f}")
c4.metric(
    "Volatility Span (BB)",
    f"₹{df['BB_High'].iloc[-1] - df['BB_Low'].iloc[-1]:.2f}",
)

# 5. Algorithmic Trading Signal Box
st.markdown("---")
st.subheader("⚡ Automated Algorithmic Trade Signals")
col_sig1, col_sig2 = st.columns(2)

with col_sig1:
    if df["RSI"].iloc[-1] < 30 and current_price < df["BB_Low"].iloc[-1]:
        st.success("🎯 **STRONG BUY SIGNAL:** Market Oversold + Reversal Zone")
    elif df["RSI"].iloc[-1] > 70 and current_price > df["BB_High"].iloc[-1]:
        st.error("⚠️ **STRONG SELL SIGNAL:** Overbought Resistance Hit")
    else:
        st.warning("🔄 **NEUTRAL / SIDEWAYS:** No Clear Trigger")

with col_sig2:
    if df["MACD"].iloc[-1] > 0:
        st.info("📈 **Trend Velocity:** Bullish Momentum Active")
    else:
        st.info("📉 **Trend Velocity:** Bearish Pressure Dominant")

# 6. Candlestick Dynamic Chart Terminal
st.markdown("---")
st.subheader("📈 Interactive Technical Chart Terminal")

fig = go.Figure()
fig.add_trace(
    go.Candlestick(
        x=df.index,
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="Nifty 50",
    )
)
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["SMA_20"],
        line=dict(color="yellow", width=1.5),
        name="SMA 20",
    )
)
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["EMA_50"],
        line=dict(color="cyan", width=1.5),
        name="EMA 50",
    )
)
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["BB_High"],
        line=dict(color="red", width=1, dash="dash"),
        name="Upper Band",
    )
)
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["BB_Low"],
        line=dict(color="green", width=1, dash="dash"),
        name="Lower Band",
    )
)

fig.update_layout(
    height=600, template="plotly_dark", xaxis_rangeslider_visible=False
)
st.plotly_chart(fig, use_container_width=True)
