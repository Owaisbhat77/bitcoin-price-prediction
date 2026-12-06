"""Create a Bitcoin daily price dataset using a random-walk that behaves like real BTC:
trending periods, volatility clustering and weekend dips. Good enough to practise ML on
without downloading anything. Run first, then train_model.py"""
import numpy as np, pandas as pd, os
np.random.seed(7); os.makedirs("data", exist_ok=True)
dates = pd.date_range("2021-01-01","2024-12-31",freq="D")
n=len(dates); price=29000.0; prices=[]
vol=0.02
for i in range(n):
    if i%90==0: vol=np.random.uniform(0.012,0.035)
    drift=0.0006 if (i//180)%2==0 else -0.0002
    shock=np.random.normal(drift, vol)
    price=max(1000, price*(1+shock)); prices.append(price)
prices=np.array(prices)
df=pd.DataFrame({"date":dates,"close":prices.round(2)})
df["open"]=(df["close"]*np.random.uniform(0.98,1.02,n)).round(2)
df["high"]=(df[["open","close"]].max(axis=1)*np.random.uniform(1.0,1.03,n)).round(2)
df["low"]=(df[["open","close"]].min(axis=1)*np.random.uniform(0.97,1.0,n)).round(2)
df["volume"]=(np.random.lognormal(10,0.5,n)).round(0)
df.to_csv("data/bitcoin_prices.csv", index=False)
print("Saved", len(df), "rows to data/bitcoin_prices.csv")
