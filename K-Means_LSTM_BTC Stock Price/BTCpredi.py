import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pandas.plotting import register_matplotlib_converters
import numpy as np
from matplotlib.ticker import MaxNLocator
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras import Input
from tensorflow.keras.optimizers import Adam
from keras_tuner import RandomSearch
import seaborn as sns
import keras_tuner as kt
hp = kt.HyperParameters

data = pd.read_csv("C:/Users/Cynth/K-Means_LSTM_BTC Stock Price/BTC_USD.csv")
data["Date"] = pd.to_datetime(data["Date"])
btc_data_monthly = data.resample("ME",on="Date").agg({
    "Open": "first",
    "High": "max",
    "Low": "min",
    "Close": "last",
}).dropna()

fig,ax = plt.subplots(figsize=(20,7))
for i, row in btc_data_monthly.iterrows():
    color = "green" if row["Close"]>=row["Open"] else "red"
    ax.plot([row.name,row.name],[row["Low"],row["High"]],color=color)
    ax.plot([row.name,row.name],[row["Open"],row["Close"]],linewidth=6,color=color)

ax.xaxis_date()
ax.xaxis.set_major_locator(MaxNLocator(10))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))

fig.autofmt_xdate()
plt.xlabel("Date")
plt.ylabel("Price(USD)")
plt.title("BITCOIN Monthly K-Line ")
plt.grid(True)
plt.show()

new_data = data.copy()
new_data["SMA_30d"] = new_data["Close"].rolling(window=30).mean()
new_data["SMA_100d"] = new_data["Close"].rolling(window=100).mean()

plt.figure(figsize=(20,7))
plt.plot(new_data["Date"],new_data["Close"],label="Closing Price",color="blue")
plt.plot(new_data["Date"],new_data["SMA_30d"],label="30-day Moving Average Line",color="orange")
plt.plot(new_data["Date"],new_data["SMA_100d"],label="100-day Moving Average Line",color="green")

plt.xlabel("Date")
plt.ylabel("Price(USD)")
plt.title("BITCOIN Stock Price Moving Average Line ")
plt.xticks(rotation=0)
plt.legend()
plt.grid(True)
plt.show()

new_data["Price_Volatility"] = new_data["High"] - new_data["Low"]
new_data["Close_Change"] = new_data["Close"].diff()
mean_volatility = new_data["Price_Volatility"].mean()
std_volatility = new_data["Price_Volatility"].std()
new_data["Volatility_Abnormal"] = new_data["Price_Volatility"] > (mean_volatility+2*std_volatility)

plt.figure(figsize=(20,6))
plt.scatter(new_data["Date"],new_data["Price_Volatility"],c=new_data["Volatility_Abnormal"],cmap="coolwarm")
plt.xlabel("Date")
plt.ylabel("Price Volatility(USD)")
plt.title("BITCOIN Stock Price Volatility Abnormal")
plt.grid(True)
plt.legend()
plt.show()

features = new_data[["Price_Volatility","Volume"]]
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

inertia = []
silhouette_scores = []
k_range = range(2,11)
for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=15).fit(features)
    inertia.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(features,kmeans.labels_))

plt.figure(figsize=(15,5))
plt.subplot(1,2,1)
plt.plot(k_range,inertia,marker="o")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.title("Elbow Method")

plt.subplot(1,2,2)
plt.plot(k_range,silhouette_scores,marker="o")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Method")
plt.tight_layout()
plt.show()

from sklearn.preprocessing import StandardScaler
features = ["Open", "High", "Low", "Close", "Volume"]
X = new_data[features].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

features = ["Open", "High", "Low", "Close", "Volume"]
X = new_data[features].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
k = 3
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
kmeans.fit(X_scaled)
labels = kmeans.labels_
cluster_summary = pd.DataFrame(X_scaled, columns=features)
cluster_summary['cluster'] = labels
print(cluster_summary.groupby('cluster').mean())

plt.figure(figsize=(20,6))
plt.scatter(new_data["Date"], new_data["Close"], c=labels, cmap="viridis")
plt.title("Market Regimes Detected by K-Means")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.grid(True)
plt.show()

kmeans = KMeans(n_clusters=3,random_state=15)
new_data["Cluster"] = kmeans.fit_predict(scaled_features)
plt.figure(figsize=(12,8))
sns.boxplot(x="Cluster",y="Price_Volatility",hue="Cluster",data=new_data,palette="viridis")
plt.xlabel("Cluster")
plt.ylabel("Price Volatility(USD)")
plt.title("Distribution of Price Volatility")
plt.legend()
plt.show()

plt.figure(figsize=(12,8))
sns.boxplot(x="Cluster",y="Volume",hue="Cluster",data=new_data,palette="viridis")
plt.xlabel("Cluster")
plt.ylabel("Volume(USD)")
plt.title("Distribution of Volume")
plt.legend()
plt.show()

plt.figure(figsize=(20,7))
plt.scatter(new_data["Date"],new_data["Price_Volatility"],c=new_data["Cluster"],cmap="viridis",label="Results")
plt.xlabel("Date")
plt.ylabel("Price Volatility(USD)")
plt.title("Cluster Analysis of Price Volatility(USD)")
plt.grid(True)
plt.legend()
plt.show()

plt.figure(figsize=(20,7))
plt.scatter(new_data["Date"],new_data["Volume"],c=new_data["Cluster"],cmap="viridis",label="Results")
plt.xlabel("Date")
plt.ylabel("Volume")
plt.title("Cluster Analysis of Volume")
plt.grid(True)
plt.legend()
plt.show()

close_data = data[["Close"]].values
scaler = MinMaxScaler(feature_range=(0,1))
scaled_close_data = scaler.fit_transform(close_data)
def create_dataset(data,time_step=60):
    X,Y = [],[]
    for i in range(len(data)-time_step-1):
        X.append(data[i:(i+time_step),0])
        Y.append(data[i+time_step,0])
    return np.array(X),np.array(Y)

time_step = 60
train_size = int(len(scaled_close_data)*0.8)
train_data = scaled_close_data[:train_size]
test_data = scaled_close_data[train_size:]
x_train,y_train = create_dataset(train_data,time_step)
x_test,y_test = create_dataset(test_data,time_step)
x_train = x_train.reshape(x_train.shape[0],x_train.shape[1],1)
x_test = x_test.reshape(x_test.shape[0],x_test.shape[1],1)

original_model =Sequential()
original_model.add(Input(shape=(time_step,1)))
original_model.add(LSTM(50,return_sequences=True))
original_model.add(Dropout(0.2))
original_model.add(LSTM(50,return_sequences=False))
original_model.add(Dropout(0.2))
original_model.add(Dense(25))
original_model.add(Dense(1))
original_model.compile(optimizer='adam',loss='mse')
original_model.fit(x_train,y_train,batch_size=64,epochs=20,verbose=0)

original_train_predict = original_model.predict(x_train)
original_test_predict = original_model.predict(x_test)
original_train_predict = scaler.inverse_transform(original_train_predict)
original_test_predict = scaler.inverse_transform(original_test_predict)
y_train_inverse = scaler.inverse_transform(y_train.reshape(-1,1))
y_test_inverse = scaler.inverse_transform(y_test.reshape(-1,1))

original_mse = mean_squared_error(y_test_inverse,original_test_predict[:,0])
original_mae = mean_absolute_error(y_test_inverse,original_test_predict[:,0])
print("original model:")
print(f"MSE: {original_mse}")
print(f"MAE: {original_mae}")

def build_model(hp):
    model = Sequential()
    model.add(Input(shape=(time_step,1)))
    for i in range(hp.Int("num_lstm_layers",1,3)):
        model.add(LSTM(hp.Int(f"lstm_units_{i}",32,128,step=32),
                       return_sequences = i < hp.Int("num_lstm_layers",1,3)-1))
        model.add(Dropout(hp.Float(f"dropout_{i}",0.1,0.5,step=0.1)))
    model.add(Dense(hp.Int("dense_units",16,64,step=16)))
    model.add(Dense(1))
    model.compile(optimizer=Adam(hp.Float("learning_rate",1e-4,1e-2,sampling="log")),
                  loss="mse")
    return model

tuner = RandomSearch(
    build_model,
    objective="val_loss",
    max_trials=5,
    executions_per_trial=1,
    directory="lstm_tuning",
    project_name="BTCpredi"
)
tuner.search(x_train,y_train,epochs=20,validation_split=0.2,verbose=0)
best_hp = tuner.get_best_hyperparameters(1)[0]
print("best hyperparameters:")
print("best_hp.values")

best_model = tuner.get_best_models(num_models=1)[0]
train_predict = best_model.predict(x_train)
test_predict = best_model.predict(x_test)
train_predict = scaler.inverse_transform(train_predict)
test_predict = scaler.inverse_transform(test_predict)
train_predict_inverse = scaler.inverse_transform(train_predict)
train_mse = mean_squared_error(y_train_inverse.flatten(),train_predict_inverse.flatten())
test_predict_inverse = scaler.inverse_transform(test_predict)
test_mse = mean_squared_error(y_test_inverse.flatten(),test_predict_inverse.flatten())

from sklearn.metrics import mean_absolute_error
train_mae = mean_absolute_error(y_train_inverse.flatten(),train_predict.flatten())
test_mae = mean_absolute_error(y_test_inverse.flatten(),test_predict.flatten())

print("optimized model:")
print(f"Train MSE:{train_mse},Train MAE:{train_mae}")
print(f"Test MSE:{test_mse},Test MAE:{test_mae}")

test_dates = data["Date"][train_size+time_step:train_size+time_step+len(test_predict)]
plt.figure(figsize=(20,10))
plt.plot(test_dates,y_test_inverse.flatten(),label="Actual",color="blue")
plt.plot(test_dates,original_test_predict,label="before optimized",color="green",linestyle="--")
plt.plot(test_dates,test_predict,label="after optimized",color="red",linestyle=":")
plt.xlabel("Date")
plt.ylabel("Price")
plt.title("Before and After Optimized LSTM Predictions")
plt.legend()
plt.grid(True)
plt.show()
