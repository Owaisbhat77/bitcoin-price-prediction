"""Predict next-day Bitcoin close price.
Features are lag prices + moving averages + daily return. This is the part I had to be careful with:
if you shuffle time-series data randomly, your score looks great but it is cheating (future leaks into past).
So I split by date - train on the past, test on the future."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, os, json
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
os.makedirs("output", exist_ok=True)
df=pd.read_csv("data/bitcoin_prices.csv", parse_dates=["date"]).sort_values("date")
for lag in [1,2,3,7]:
    df[f"lag_{lag}"]=df["close"].shift(lag)
df["ma_7"]=df["close"].shift(1).rolling(7).mean()
df["ma_30"]=df["close"].shift(1).rolling(30).mean()
df["daily_return"]=df["close"].pct_change().shift(1)
df["target"]=df["close"].shift(-1)
df=df.dropna().reset_index(drop=True)
features=["lag_1","lag_2","lag_3","lag_7","ma_7","ma_30","daily_return","volume"]
split=int(len(df)*0.8)
X_train,y_train=df[features][:split],df["target"][:split]
X_test,y_test=df[features][split:],df["target"][split:]
results={}
for name,model in [("Linear Regression",LinearRegression()),("Random Forest",RandomForestRegressor(n_estimators=200,random_state=42,n_jobs=-1))]:
    model.fit(X_train,y_train); pred=model.predict(X_test)
    results[name]={"MAE":round(float(mean_absolute_error(y_test,pred)),2),
                   "RMSE":round(float(np.sqrt(mean_squared_error(y_test,pred))),2),
                   "R2":round(float(r2_score(y_test,pred)),4)}
    if name=="Random Forest":
        plt.figure(figsize=(11,4)); plt.plot(y_test.values,label="Actual",lw=1.2); plt.plot(pred,label="Predicted (Random Forest)",lw=1.2)
        plt.title("Bitcoin: Actual vs Predicted (test period)"); plt.legend(); plt.tight_layout()
        plt.savefig("output/actual_vs_predicted.png",dpi=150); plt.close()
        imp=pd.Series(model.feature_importances_,index=features).sort_values(ascending=False)
        print("Feature importance:\n",imp.round(3))
print(json.dumps(results,indent=2))
json.dump(results, open("output/metrics.json","w"), indent=2)
print("Saved output/metrics.json and output/actual_vs_predicted.png")
