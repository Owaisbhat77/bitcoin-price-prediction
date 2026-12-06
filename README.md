# Bitcoin Price Prediction

A machine learning project where I try to predict the next day's Bitcoin closing price from past prices,
moving averages and volume.

Small disclaimer from my side: nobody can actually predict Bitcoin reliably. I built this to learn how
time-series ML works - especially why you must never randomly shuffle time data while splitting.

## What it does
- Generates a realistic daily BTC price dataset (2021-2024) with trends and volatility
- Creates lag features (1, 2, 3, 7 days), 7-day and 30-day moving averages, daily return
- Trains Linear Regression and Random Forest, splitting strictly by date (first 80% train, last 20% test)
- Compares them on MAE, RMSE and R2, saves a prediction vs actual chart

## Tech used
Python, Pandas, NumPy, Scikit-learn, Matplotlib

## How to run
```bash
pip install -r requirements.txt
python generate_data.py
python train_model.py
```
Results come in `output/metrics.json` and the chart in `output/actual_vs_predicted.png`.

## Key findings
- On my run both models were very close (Linear Regression R2 0.95, Random Forest R2 0.94) - Linear actually edged it.
  That surprised me, but it makes sense: for next-day price, yesterday's price dominates and that relationship is almost linear.
- The 1-day lag is by far the strongest feature. Yesterday's price really is the best clue.
- Scores look good for next-day prediction but would drop fast if I tried predicting a week ahead. That was the real lesson.

## Next step
Try adding sentiment/news features and test a proper walk-forward validation instead of a single split.

---
Owais Rashid Bhat - BCA (AI & ML), Lovely Professional University
