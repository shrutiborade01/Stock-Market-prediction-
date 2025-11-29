import streamlit as st 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from keras.models import load_model
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler

# Set page config for better visibility
st.set_page_config(page_title="StockSavy", page_icon="📈", layout="wide")

# Set title and logo in one line with enhanced styling
st.markdown(
    """
    <style>
        .main-title {
            display: flex;
            align-items: center;
            font-size: 40px;
            font-weight: bold;
            color: #ff5733;
            background-color: #222831;
            padding: 10px;
            border-radius: 10px;
            text-align: center;
            width: 100%;
        }
        .sidebar .sidebar-content {
            background-color: #393e46;
        }
        
        .main-container {
            background-image: url('static/stock_watermark.png.webp');
            background-size: cover;
            background-position: center;
            padding: 20px;
            background-blend-mode: overlay;
            background-color: rgba(0, 0, 0, 0.5);
        }
    </style>
    """,
    unsafe_allow_html=True
)

col1, col2 = st.columns([1, 5])
with col1:
    st.image("static/stock_logo.png", width=70)
with col2:
    st.markdown("<div class='main-title'>📈 StockSavy 🚀</div>", unsafe_allow_html=True)

stock = st.text_input("Enter the Stock ID", "TCS.NS")

from datetime import datetime
end = datetime.now()
start = datetime(end.year-40, end.month, end.day)

TCS_data = yf.download(stock, start, end)
TCS_data.columns = ['_'.join(col) for col in TCS_data.columns]
col = '_'.join(['Close', stock])

model = load_model("IBM_1.8_200_acc.keras")

st.subheader("📊 Stock Data")
st.dataframe(TCS_data.style.set_properties(**{'background-color': '#f5f5f5', 'border-radius': '5px'}))

splitting_len = int(len(TCS_data) * 0.7)
x_test = pd.DataFrame(TCS_data[col][splitting_len:])

def plot_graph(values, full_data, extra_data=0, extra_dataset=None):
    fig = plt.figure(figsize=(12, 5))
    plt.plot(values, 'orange', label='Moving Average')
    plt.plot(full_data[col], 'b', alpha=0.5, label='Original Price')
    if extra_data:
        plt.plot(extra_dataset, label='Comparison MA')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    return fig

# Display Moving Averages in two columns
col1, col2 = st.columns(2)

with col1:
    st.subheader(f"📈 {stock} MA for 250 days")
    TCS_data['MA_for_250_days'] = TCS_data[col].rolling(250).mean()
    st.pyplot(plot_graph(TCS_data['MA_for_250_days'], TCS_data))

    st.subheader(f"📈 {stock} MA for 100 days")
    TCS_data['MA_for_100_days'] = TCS_data[col].rolling(100).mean()
    st.pyplot(plot_graph(TCS_data['MA_for_100_days'], TCS_data))

with col2:
    st.subheader(f"📈 {stock} MA for 200 days")
    TCS_data['MA_for_200_days'] = TCS_data[col].rolling(200).mean()
    st.pyplot(plot_graph(TCS_data['MA_for_200_days'], TCS_data))

    st.subheader(f"📈 {stock} MA for 100 and 250 days")
    TCS_data['MA_for_100_days'] = TCS_data[col].rolling(100).mean()
    st.pyplot(plot_graph(TCS_data['MA_for_100_days'], TCS_data, 1, TCS_data['MA_for_250_days']))

scalar = MinMaxScaler(feature_range=(0, 1))
scaled_data = scalar.fit_transform(x_test[[col]])

x_data = []
y_data = []
count = 0
for i in range(200, len(scaled_data)):
    x_data.append(scaled_data[i-200:i])
    y_data.append(scaled_data[i])
    count = i
x_data, y_data = np.array(x_data), np.array(y_data)

predictions = model.predict(x_data)
inv_pred = scalar.inverse_transform(predictions)
inv_y_test = scalar.inverse_transform(y_data)

plotting_data = pd.DataFrame(
    {'Original_test_data': inv_y_test.reshape(-1),
     'Predictions': inv_pred.reshape(-1)
    }, index=TCS_data.index[splitting_len+200:]
)

st.subheader(f"📉 {stock} Original vs Predicted Price")
col1, col2 = st.columns([1, 2])
with col1:
    st.dataframe(plotting_data.style.set_properties(**{'background-color': '#f5f5f5'}))
with col2:
    fig = plt.figure(figsize=(15, 10))
    plt.plot(pd.concat([TCS_data[col][:splitting_len+50], plotting_data], axis=0))
    plt.legend(['Data - Not used', 'Original Test Data', 'Predicted Test Data'])
    plt.grid(True, linestyle='--', alpha=0.7)
    st.pyplot(fig)

new_data = scaled_data[count-199:count+1]
new_data = new_data.reshape(1, 200, 1)
new_data = np.array(new_data)

tw_pred = model.predict(new_data)
inv_tw_pred = scalar.inverse_transform(tw_pred)
value = inv_tw_pred[0, 0]

st.markdown(f"<h1 style='color: #33cc33; text-align: center; background-color: #222831; padding: 10px; border-radius: 5px;'>📊 {stock} Tomorrow's Prediction: {value:.2f}</h1>", unsafe_allow_html=True)

st.header("🏆 Top 50 P/E Percentile-Based Companies")

new_data = pd.read_csv('New//Final_Data.csv')
new_data.sort_values(by='PE Percentile', inplace=True, ascending=False)
new_data = new_data[:50]
new_data.reset_index(drop=True, inplace=True)
st.dataframe(new_data.style.set_properties(**{'background-color': '#f5f5f5', 'border-radius': '5px'}))
