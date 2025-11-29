from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import yfinance as yf
import pandas as pd

app = Flask(__name__, static_folder='static', template_folder='templates')
CORS(app)  # Allow frontend requests

@app.route('/')
def index():
    return render_template("index.html")  # Load the frontend HTML file

@app.route('/get_stock_data', methods=['GET'])
def get_stock_data():
    stock_ticker = request.args.get('stock', 'TCS.NS').upper()  # Convert to uppercase
    from datetime import datetime
    end = datetime.now()
    start = datetime(end.year-40,end.month,end.day)
    stock = yf.Ticker(stock_ticker)
    stock = yf.download(stock,start,end)
    stock.columns = ['_'.join(col) for col in stock_ticker.columns]
    col = '_'.join(['Close', stock])

    try:
        hist = stock.history(period="1y")  # Fetch last 1 year of data
        if hist.empty:
            return jsonify({"error": f"No data found for {stock_ticker}"}), 404

        hist.reset_index(inplace=True)
        hist["Date"] = hist["Date"].astype(str)

        # Calculate Moving Averages
        hist["MA_100"] = hist["Close"].rolling(100).mean()
        hist["MA_200"] = hist["Close"].rolling(200).mean()
        hist["MA_250"] = hist["Close"].rolling(250).mean()

        # Ensure missing values are filled to prevent frontend errors
        hist.fillna(0, inplace=True)

        # Dummy prediction (last closing price * 1.02)
        prediction = round(hist["Close"].iloc[-1] * 1.02, 2)

        response_data = {
            "dates": hist["Date"].tolist(),
            "openPrice": hist["Open"].tolist(),
            "highPrice": hist["High"].tolist(),
            "lowPrice": hist["Low"].tolist(),
            "closingPrice": hist["Close"].tolist(),
            "adjClose": hist["Adj Close"].tolist(),
            "volume": hist["Volume"].tolist(),
            "ma100": hist["MA_100"].tolist(),
            "ma200": hist["MA_200"].tolist(),
            "ma250": hist["MA_250"].tolist(),
            "prediction": prediction
        }
        return jsonify(response_data)

    except Exception as e:
        return jsonify({"error": f"Failed to fetch data: {str(e)}"}), 500

if __name__ == '__main__':
    print("Starting Flask server...")
    app.run(debug=True)
