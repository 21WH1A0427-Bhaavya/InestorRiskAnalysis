import numpy as np
import pandas as pd
import yfinance as yf #historical market data - OHLCV prices
from datetime import datetime
from pathlib import Path

# 1. Generate synthetic trades
# who traded what, when, how much, buy/sell - investors activity

np.random.seed(42) #to reproduce synthetic data - same random trades
#simple data lake structure (ETL)
Path("data/raw/raw_transactions").mkdir(parents=True, exist_ok=True)
Path("data/raw/raw_market_data").mkdir(parents=True, exist_ok=True)
Path("data/curated").mkdir(parents=True, exist_ok=True)
print("Done creating folders.")

NUM_USERS = 200 #investores simulated - entities
USER_IDS = list(range(1, NUM_USERS + 1)) #1-200 ids generated
#instruments - 20 liquid stocks
SYMBOLS = [
    "AAPL",
    "MSFT",
    "GOOG",
    "AMZN",
    "META",
    "TSLA",
    "NVDA",
    "JPM",
    "BAC",
    "V",
    "MA",
    "JNJ",
    "PG",
    "XOM",
    "SPY",
    "QQQ",
    "IWM",
    "BABA",
    "TCEHY",
    "NFLX",
]
#tiem period - 3yrs (downstream aggreagation and feature alignment with calendar day)
START_DATE = datetime(2022, 1, 1) #start simulatioon window
END_DATE = datetime(2024, 12, 31) #end simulation window
all_dates = pd.date_range(start=START_DATE, end=END_DATE, freq="D")

#synthetic transaction records
rows = []
for user in USER_IDS:
    base_trades = np.random.randint(0, 4) #base daily trading intensity (0-3 trades/day)
    for date in all_dates:
        num_trades = max(0, int(np.random.normal(loc=base_trades, scale=1))) #sampling over actual trades on that day - slight variations 
        for _ in range(num_trades):
            symbol = np.random.choice(SYMBOLS) #random intrument
            qty = np.random.randint(1, 300) #random trade size
            price = np.random.uniform(10, 500) #random trade price
            side = np.random.choice(["buy", "sell"], p=[0.6, 0.4]) #biased towards buys
            rows.append([user, date, symbol, qty, price, side])

#fact table of individual trades - user, trade, qty, price, buy/sell
txns = pd.DataFrame(
    rows, columns=["user_id", "timestamp", "symbol", "qty", "price", "side"]
).sort_values(["user_id", "timestamp"]).reset_index(drop=True)

out_path = Path("data/raw/raw_transactions/transactions_multiuser.csv")
txns.to_csv(out_path, index=False)
print(f"Saved transactions to {out_path}") #realsitic transformation log for EXTRACT STAGE

# 2. Download market data
# daily close prices for same symbols over same date range

START_DATE_STR = START_DATE.strftime("%Y-%m-%d") #datetiem to string according to yfinance
END_DATE_STR = END_DATE.strftime("%Y-%m-%d")

print("Downloading market data from yfinance...")
#yahoo finance api called to download OHLCV data for all symbold over the period
data = yf.download(SYMBOLS, start=START_DATE_STR, end=END_DATE_STR)
print("Downloaded market data with columns:", data.columns) #multi index with price type and ticker

prices = data["Close"].reset_index().rename(columns={"Date": "date"}) #selecting onky closing price to a date column

# Handle possible MultiIndex columns - flattening to just date and tickers
if isinstance(prices.columns, pd.MultiIndex):
    prices.columns = ["date"] + [col[1] for col in prices.columns[1:]]

mkt_long = prices.melt(id_vars="date", var_name="symbol", value_name="close_price") # wide to long format - for downstream joins
mkt_long["date"] = pd.to_datetime(mkt_long["date"]).dt.date
#trand=sformation to clean dimension table - mkt_long(date, symbol, close_price) each row is a triple
print("Market long shape:", mkt_long.shape) #EXTRACT STAGE for external data

# 3. Enrich transactions with market price

txns = pd.read_csv(
    "data/raw/raw_transactions/transactions_multiuser.csv",
    parse_dates=["timestamp"],
) #raw trades - parsing timstamp column to datetime
txns["date"] = txns["timestamp"].dt.date #no time only pure date
#joining trades with market data on symbol and date - left join 
#pulling close price fro each trade
txns_enriched = txns.merge(mkt_long, on=["symbol", "date"], how="left")
#no closing price then trade's own price taken (holiday)
txns_enriched["mkt_price"] = txns_enriched["close_price"].fillna(txns_enriched["price"])
#keeping market price and removing close price
txns_enriched.drop(columns=["close_price"], inplace=True)
print("Enriched shape:", txns_enriched.shape)

txns_enriched.to_csv("data/curated/txns_enriched.csv", index=False)
print("Saved data/curated/txns_enriched.csv")


# 4. Daily behavior features - aggregate trade-level data to daily behaviour per user
#TRANSFORM stage - get net trades, net direction quantity (for day to classify as net buying or net selling)
df = pd.read_csv("data/curated/txns_enriched.csv", parse_dates=["timestamp"])
df["date"] = pd.to_datetime(df["date"]).dt.date

daily = (
    df.groupby(["user_id", "date"]) #for each pair computing..
    .agg(
        trades_per_day=("symbol", "count"), #number of trades
        total_qty=("qty", "sum"), #total quantity traded
        avg_trade_price=("price", "mean"), #avg tx price
        buys=("side", lambda x: (x == "buy").sum()), #count of buy trades
        sells=("side", lambda x: (x == "sell").sum()), #count of sell trades
    )
    .reset_index()
)

daily = daily.sort_values(["user_id", "date"]).reset_index(drop=True)

daily["net_trades"] = daily["buys"] - daily["sells"] #indicates net buying = positive or net selling = negative or balanced
daily["net_qty"] = daily["total_qty"] * daily["net_trades"].apply(
    lambda x: 1 if x > 0 else (-1 if x < 0 else 0)
)
daily["avg_trade_price"] = daily["avg_trade_price"].fillna(0.0)

# Rolling features - sliding windown features to compare recent behaniour activity to personal baseline 
#DRIFT DETECTION - time series features with window aggregations and personal baselines
window = 30
#sort by user and date
daily = daily.sort_values(["user_id", "date"]).reset_index(drop=True)
daily["date"] = pd.to_datetime(daily["date"])
#tardes per day ove rthe last 30 days

#30 day sum of trades and net quantity to comapre with own long term baseline
daily["freq_30d"] = (
    daily.groupby("user_id")["trades_per_day"]
    .rolling(window=window, min_periods=1)
    .sum()
    .reset_index(level=0, drop=True)
)
daily["net_qty_30d"] = (
    daily.groupby("user_id")["net_qty"]
    .rolling(window=window, min_periods=1)
    .sum()
    .reset_index(level=0, drop=True)
)
#long term avg trading frequency per user from start to present
daily["freq_baseline"] = (
    daily.groupby("user_id")["trades_per_day"]
    .expanding()
    .mean()
    .reset_index(level=0, drop=True)
)
daily["net_qty_baseline"] = (
    daily.groupby("user_id")["net_qty"]
    .expanding()
    .mean()
    .reset_index(level=0, drop=True)
)

eps = 1e-6
# = 1 (recent frequency simlar to historical)
# > 1 = trading more intensely
# >> 1 = strong upward drift activity
daily["freq_drift_ratio"] = daily["freq_30d"] / (daily["freq_baseline"] + eps)
daily["net_qty_drift_diff"] = daily["net_qty_30d"] - daily["net_qty_baseline"]

daily.to_csv("data/curated/investor_behavior_features.csv", index=False)
print("Saved data/curated/investor_behavior_features.csv (first pass)")

# 5. Concentration HHI - portfolio concentration = Herfindahl–Hirschman Index (HHI)

#TRANSFORM STAGE = portfolio level risk feature
# for each user and day compute how concentrated their trades are across symbols
#if all volume on one symbol = HHI IS 1
#spread = lower
df["date"] = pd.to_datetime(df["date"]).dt.date
#how much user traded on each symbol that day
daily_symbol = (
    df.groupby(["user_id", "date", "symbol"])
    .agg(symbol_qty=("qty", "sum"))
    .reset_index()
)
#total quantity traded that day
daily_total = (
    daily_symbol.groupby(["user_id", "date"])
    .agg(total_qty_day=("symbol_qty", "sum"))
    .reset_index()
)

daily_symbol = daily_symbol.merge(daily_total, on=["user_id", "date"], how="left")
#symbol qty / total qty
daily_symbol["share"] = daily_symbol["symbol_qty"] / daily_symbol["total_qty_day"].replace(0, 1) #replacing division by 0

hhi = (
    daily_symbol.groupby(["user_id", "date"])
    .agg(concentration_hhi=("share", lambda x: (x**2).sum()))
    .reset_index()
) #sum(share**2)

daily["date"] = pd.to_datetime(daily["date"])
hhi["date"] = pd.to_datetime(hhi["date"])

daily = daily.merge(hhi, on=["user_id", "date"], how="left")
daily["concentration_hhi"] = daily["concentration_hhi"].fillna(0.0)


# 6. P&L and volatility - RISK DIMENSION
# p&l and its volatility over time

df = df.sort_values(["symbol", "date"])
df["prev_mkt_price"] = df.groupby("symbol")["mkt_price"].shift(1) #prev day market price per symbol
df["price_change"] = df["mkt_price"] - df["prev_mkt_price"]

df["trade_pnl"] = df["qty"] * df["price_change"] * df["side"].map(
    {"buy": 1, "sell": -1}
)
#approx how much trade gain or lost due to price movement

daily_pnl = (
    df.groupby(["user_id", "date"])
    .agg(daily_pnl=("trade_pnl", "sum"))
    .reset_index()
)

daily["date"] = pd.to_datetime(daily["date"])
daily_pnl["date"] = pd.to_datetime(daily_pnl["date"])

daily = daily.merge(daily_pnl, on=["user_id", "date"], how="left")
daily["daily_pnl"] = daily["daily_pnl"].fillna(0.0)
daily = daily.sort_values(["user_id", "date"]).reset_index(drop=True)
daily["date"] = pd.to_datetime(daily["date"])

daily["pnl_vol_30d"] = (
    daily.groupby("user_id")["daily_pnl"]
    .rolling(window=30, min_periods=5)
    .std()
    .reset_index(level=0, drop=True)
)

# -----------------------------
# 7. Drift flags and risk state
# -----------------------------

freq_q = daily["freq_drift_ratio"].quantile(0.75)
conc_q = daily["concentration_hhi"].quantile(0.75)

FREQ_RATIO_THRESHOLD = freq_q
CONC_THRESHOLD = conc_q
VOL_PCTL = 0.9

daily["is_freq_drift"] = daily["freq_drift_ratio"] > FREQ_RATIO_THRESHOLD
daily["is_concentrated"] = daily["concentration_hhi"] > CONC_THRESHOLD


def flag_high_vol(group):
    thresh = group["pnl_vol_30d"].quantile(VOL_PCTL)
    return group["pnl_vol_30d"] > thresh


daily["is_high_vol"] = (
    daily.groupby("user_id", group_keys=False)
    .apply(flag_high_vol)
)

def label_state(row):
    flags = int(row["is_freq_drift"]) + int(row["is_concentrated"]) + int(
        row["is_high_vol"]
    )
    if flags == 0:
        return "normal"
    elif flags == 1:
        return "elevated"
    else:
        return "high_risk"


daily["risk_state"] = daily.apply(label_state, axis=1)

daily = daily.sort_values(["user_id", "date"]).reset_index(drop=True)

daily["cum_pnl"] = daily.groupby("user_id")["daily_pnl"].cumsum()
daily["cum_pnl_running_max"] = daily.groupby("user_id")["cum_pnl"].cummax()
daily["drawdown"] = daily["cum_pnl"] - daily["cum_pnl_running_max"]

daily["max_drawdown_90d"] = (
    daily.groupby("user_id")["drawdown"]
    .rolling(window=90, min_periods=1)
    .min()
    .reset_index(level=0, drop=True)
)
daily["max_drawdown_90d"] = daily["max_drawdown_90d"].fillna(daily["drawdown"])

daily.to_csv("data/curated/investor_behavior_features.csv", index=False)
print("Saved data/curated/investor_behavior_features.csv (final)")

# -----------------------------
# 8. Drift signals & risk metrics CSVs
# -----------------------------

drift_signals = daily[
    [
        "user_id",
        "date",
        "trades_per_day",
        "freq_30d",
        "freq_baseline",
        "freq_drift_ratio",
        "concentration_hhi",
        "pnl_vol_30d",
        "is_freq_drift",
        "is_concentrated",
        "is_high_vol",
        "risk_state",
    ]
].copy()
drift_signals["date"] = pd.to_datetime(drift_signals["date"]).dt.date
drift_signals.to_csv("data/curated/drift_signals.csv", index=False)
print("Saved data/curated/drift_signals.csv")

risk_metrics = daily[
    [
        "user_id",
        "date",
        "daily_pnl",
        "cum_pnl",
        "pnl_vol_30d",
        "drawdown",
        "max_drawdown_90d",
        "risk_state",
    ]
].copy()
risk_metrics["date"] = pd.to_datetime(risk_metrics["date"])
risk_metrics.to_csv("data/curated/risk_metrics.csv", index=False)
print("Saved data/curated/risk_metrics.csv")

# -----------------------------
# 8b. Simple segment labels
# -----------------------------
segments = daily[["user_id", "date", "risk_state"]].copy()
segments["segment"] = segments["risk_state"].map(
    {"normal": "Low", "elevated": "Medium", "high_risk": "High"}
)
segments.to_csv("data/curated/investor_segments.csv", index=False)
print("Saved data/curated/investor_segments.csv")

# 9. Build ML dataset

#behaviour features - freq, HHI
beh = pd.read_csv(
    "data/curated/investor_behavior_features.csv", parse_dates=["date"]
)
#daily risk metrics - P&L, volatility, dragdown
risk = pd.read_csv("data/curated/risk_metrics.csv", parse_dates=["date"])
#drift signals - how many normal/elevated/high_risk states
ds = pd.read_csv("data/curated/drift_signals.csv")
print("Risk state distribution:")
print(ds["risk_state"].value_counts(normalize=True))

#whether investor hits a big dragdown within next 7 days
HORIZON_DAYS = 7 #7 days into the future prediction
DRAWDOWN_THRESHOLD = -5000 #anything below = HIGH RISK

#looks at dragdown values from day i to i+7, takes min dragdown and stores in future_min_dragdown_7d
def compute_future_drawdown(group):
    group = group.sort_values("date").reset_index(drop=True)
    dd = group["drawdown"].values
    n = len(group)
    future_min = []
    for i in range(n):
        j_end = min(n, i + HORIZON_DAYS + 1)
        future_min.append(dd[i:j_end].min())
    group["future_min_drawdown_7d"] = future_min
    return group


risk = risk.groupby("user_id", group_keys=False).apply(compute_future_drawdown)
risk["future_high_risk"] = (
    risk["future_min_drawdown_7d"] <= DRAWDOWN_THRESHOLD
).astype(int) #1 = high risk event else 0

risk_feats = risk[
    [
        "user_id",
        "date",
        "daily_pnl",
        "cum_pnl",
        "pnl_vol_30d",
        "drawdown",
        "max_drawdown_90d",
        "risk_state",
        "future_min_drawdown_7d",
        "future_high_risk",
    ]
].copy()

beh_feats = beh[
    [
        "user_id",
        "date",
        "trades_per_day",
        "freq_30d",
        "freq_baseline",
        "freq_drift_ratio",
        "concentration_hhi",
    ]
].copy()

ml_df = risk_feats.merge(beh_feats, on=["user_id", "date"], how="left")

ml_df = ml_df.dropna(subset=["future_min_drawdown_7d"]).reset_index(drop=True)

state_map = {"normal": 0, "elevated": 1, "high_risk": 2}
ml_df["risk_state_enc"] = ml_df["risk_state"].map(state_map).fillna(0).astype(int)

ml_df.to_csv("data/curated/ml_dataset.csv", index=False)
print("Saved data/curated/ml_dataset.csv")


# 10. Train logistic regression

from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler #sacle features
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer    #missing values filing

ml_df = pd.read_csv("data/curated/ml_dataset.csv", parse_dates=["date"])

split_date = "2023-12-31"
train = ml_df[ml_df["date"] <= split_date].copy()
test = ml_df[ml_df["date"] > split_date].copy()
#all data upto 2023 for training, latter for testing

feature_cols = [
    "daily_pnl",
    "cum_pnl",
    "pnl_vol_30d",
    "drawdown",
    "max_drawdown_90d",
    "trades_per_day",
    "freq_drift_ratio",
    "concentration_hhi",
    "risk_state_enc",
]

X_train = train[feature_cols]
y_train = train["future_high_risk"]
X_test = test[feature_cols]
y_test = test["future_high_risk"]

#repalce missing vals with median
imputer = SimpleImputer(strategy="median")
X_train_imp = imputer.fit_transform(X_train)
X_test_imp = imputer.transform(X_test)

#normalise features to sero mean and unit variance (for LR)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_imp)
X_test_scaled = scaler.transform(X_test_imp)

#binary classifier predicts prob of high risk events
clf = LogisticRegression(max_iter=1000, class_weight="balanced")
clf.fit(X_train_scaled, y_train)

y_pred = clf.predict(X_test_scaled)
y_prob = clf.predict_proba(X_test_scaled)[:, 1]

print("Classification report:")
print(classification_report(y_test, y_pred))
print("AUC:", roc_auc_score(y_test, y_prob))

test_out = test[["user_id", "date"]].copy()
test_out["future_high_risk_prob"] = y_prob
test_out.to_csv("data/curated/ml_future_risk_scores.csv", index=False)
print("Saved data/curated/ml_future_risk_scores.csv")

print("Pipeline completed successfully.")
