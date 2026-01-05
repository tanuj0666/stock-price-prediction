import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tkinter import Tk, Label, Button, OptionMenu, StringVar, Toplevel
from sklearn.preprocessing import MinMaxScaler
from keras.layers import Dense, LSTM
from keras.models import Sequential

def process_data(company):
    file_name = f"{company}.csv"
    df = pd.read_csv(file_name)
    # Keep only Close
    df = df[['Close']]
    # Initial plot
    plt.plot(df.Close)
    plt.title(f"{company} Stock Prices")
    plt.xlabel("Time")
    plt.ylabel("Price")
    plt.show(block=False)
    # Train-test split
    split = int(len(df) * 0.70)
    data_training = df[:split]
    data_testing = df[split:]
    # Scaling
    scaler = MinMaxScaler(feature_range=(0, 1))
    data_training_array = scaler.fit_transform(data_training)
    # Prepare training data
    x_train, y_train = [], []
    for i in range(100, data_training_array.shape[0]):
        x_train.append(data_training_array[i-100:i])
        y_train.append(data_training_array[i, 0])

    x_train = np.array(x_train).reshape(-1, 100, 1)
    y_train = np.array(y_train)
    # LSTM model
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(100, 1)),
        LSTM(50, return_sequences=True),
        LSTM(50),
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(x_train, y_train, epochs=20, verbose=0)

    # Prepare testing data
    past_100_days = data_training.tail(100)
    final_df = pd.concat([past_100_days, data_testing], ignore_index=True)
    input_data = scaler.transform(final_df)

    x_test, y_test = [], []
    for i in range(100, input_data.shape[0]):
        x_test.append(input_data[i-100:i])
        y_test.append(input_data[i, 0])

    x_test = np.array(x_test).reshape(-1, 100, 1)
    y_test = np.array(y_test).reshape(-1, 1)

    # Prediction
    y_predicted = model.predict(x_test)
    y_predicted = scaler.inverse_transform(y_predicted)
    y_test = scaler.inverse_transform(y_test)

    # Plot results
    def plot_results():
        plt.figure(figsize=(12, 6))
        plt.plot(y_test, label="Original Price")
        plt.plot(y_predicted, label="Predicted Price")
        plt.xlabel("Time")
        plt.ylabel("Price")
        plt.title(f"{company} Stock Price Prediction")
        plt.legend()
        plt.show(block=False)

    new_window = Toplevel(root)
    new_window.title(f"{company} Prediction")
    Label(new_window, text=f"{company} Stock Prediction").pack(pady=10)
    Button(new_window, text="Show Plot", command=plot_results).pack(pady=10)


# GUI
root = Tk()
root.title("Stock Price Prediction")
root.geometry("300x200")
Label(root, text="Select a Company", font=("Arial", 14)).pack(pady=20)
selected_company = StringVar(root)
selected_company.set("Tesla")
companies = ["Tesla", "Microsoft", "Apple", "Google"]
OptionMenu(root, selected_company, *companies).pack(pady=10)

Button(
    root,
    text="Process Dataset",
    font=("Arial", 12),
    command=lambda: process_data(selected_company.get())
).pack(pady=20)

root.mainloop()
