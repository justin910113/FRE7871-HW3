import os
import math
import yaml
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
import yfinance as yf
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

from utils import normalize_text, winsorize, contains_any

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CONF_DIR = os.path.join(PROJECT_ROOT, "conf")
OUT_DIR = None
FIG_DIR = None
TBL_DIR = None

# Ensure VADER
try:
    nltk.data.find("sentiment/vader_lexicon.zip")
except LookupError:
    nltk.download("vader_lexicon")

def load_config():
    global OUT_DIR, FIG_DIR, TBL_DIR
    with open(os.path.join(CONF_DIR, "config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    OUT_DIR = os.path.join(PROJECT_ROOT, cfg.get("out_dir","outputs"))
    FIG_DIR = os.path.join(PROJECT_ROOT, cfg.get("figures_dir","reports/figures"))
    TBL_DIR = os.path.join(PROJECT_ROOT, cfg.get("tables_dir","reports/tables"))
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(TBL_DIR, exist_ok=True)
    return cfg

def read_tweets(xlsx_path):
    df = pd.read_excel(xlsx_path, engine="openpyxl")
    df.columns = [c.strip() for c in df.columns]
    # Date/Time -> created_at
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    if "Time" in df.columns:
        # Fixed format first; fallback to auto
        t1 = pd.to_datetime(df["Time"].astype(str), format="%H:%M:%S", errors="coerce")
        if t1.isna().mean() > 0.5:
            t1 = pd.to_datetime(df["Time"].astype(str), errors="coerce")
        df["Time"] = t1.dt.strftime("%H:%M:%S")
    created = []
    for _, row in df.iterrows():
        d = row.get("Date", pd.NaT)
        t = row.get("Time", None)
        if pd.isna(d):
            created.append(pd.NaT); continue
        if pd.isna(t) or t is None:
            dt = pd.to_datetime(d)
        else:
            dt = pd.to_datetime(f"{pd.to_datetime(d).date()} {t}")
        created.append(dt)
    df["created_at"] = pd.to_datetime(created, errors="coerce")
    df = df[df["created_at"].notna()]
    df = df[df["created_at"].dt.year >= 2007]

    if "Text" not in df.columns:
        raise ValueError("Excel 檔案缺少 'Text' 欄位，無法進行情緒分析。")
    df["text_clean"] = df["Text"].astype(str).map(normalize_text).str.lower()
    return df.reset_index(drop=True)

def apply_language_filter(df, languages):
    if not languages or "Language" not in df.columns:
        return df
    return df[df["Language"].isin(languages)].copy()

def compute_vader_sentiment(df):
    sia = SentimentIntensityAnalyzer()
    df["sent_compound"] = df["text_clean"].astype(str).map(lambda s: sia.polarity_scores(s)["compound"] if isinstance(s, str) else 0.0)
    return df

def engagement_weight(row):
    likes = row.get("Number of Likes", 0) or 0
    rts = row.get("Number of Retweets", 0) or 0
    quotes = row.get("Number of Quotes", 0) or 0
    return 1.0 + math.log(1.0 + float(likes) + float(rts) + float(quotes))

def apply_weights_and_caps(df, cap_per_user_per_day=20.0):
    df["weight_raw"] = df.apply(engagement_weight, axis=1)
    if cap_per_user_per_day is None:
        df["weight"] = df["weight_raw"]; return df
    user_col = "Account Username" if "Account Username" in df.columns else None
    if user_col is None:
        df["weight"] = df["weight_raw"].clip(upper=cap_per_user_per_day)
        return df
    df["day"] = df["created_at"].dt.date
    group_sum = df.groupby([user_col, "day"])["weight_raw"].transform("sum")
    scale = np.minimum(1.0, cap_per_user_per_day / (group_sum + 1e-9))
    df["weight"] = df["weight_raw"] * scale
    df.drop(columns=["day"], inplace=True)
    return df

def assign_rule_topics(df, topic_map):
    def get_topics(text):
        tags = []
        for k, kws in topic_map.items():
            if contains_any(text, kws):
                tags.append(k)
        return tags if tags else ["other"]
    df["topics"] = df["text_clean"].map(get_topics)
    return df

def aggregate_daily(df, lower=0.01, upper=0.99):
    df["date"] = df["created_at"].dt.date
    exploded = df.explode("topics")
    per_topic = exploded.groupby(["date","topics"]).agg(
        n=("sent_compound","size"),
        sent_mean=("sent_compound","mean"),
        sent_median=("sent_compound","median"),
        neg_share=("sent_compound", lambda s: (s < 0).mean() if len(s) else np.nan)
    ).reset_index()
    # Weighted daily
    tmp = df.copy()
    tmp["sent_wins"] = winsorize(tmp["sent_compound"], lower, upper)
    tmp["w"] = winsorize(tmp["weight"], lower, upper) if "weight" in tmp.columns else 1.0
    def wmean(s):
        w = tmp.loc[s.index, "w"]
        return np.average(s, weights=w) if w.sum() > 0 else s.mean()
    daily = tmp.groupby("date").agg(
        n_tweets=("sent_wins","size"),
        sent_mean_w=("sent_wins", wmean),
        sent_median=("sent_wins","median"),
        p10=("sent_wins", lambda s: s.quantile(0.10)),
        p90=("sent_wins", lambda s: s.quantile(0.90)),
        neg_share=("sent_wins", lambda s: (s < 0).mean()),
    ).reset_index()
    daily["sent_change"] = daily["sent_mean_w"].diff()
    return daily, per_topic

def aggregate_hourly(df, lower=0.01, upper=0.99):
    # floor to the hour
    df["hour"] = df["created_at"].dt.floor("H")
    tmp = df.copy()
    tmp["sent_wins"] = winsorize(tmp["sent_compound"], lower, upper)
    tmp["w"] = winsorize(tmp["weight"], lower, upper) if "weight" in tmp.columns else 1.0
    def wmean(s):
        w = tmp.loc[s.index, "w"]
        return np.average(s, weights=w) if w.sum() > 0 else s.mean()
    hourly = tmp.groupby("hour").agg(
        n_tweets=("sent_wins","size"),
        sent_mean_w=("sent_wins", wmean)
    ).reset_index()
    hourly["sent_change"] = hourly["sent_mean_w"].diff()
    hourly["date"] = hourly["hour"].dt.date
    return hourly

def fetch_prices(tickers):
    data = yf.download(tickers, auto_adjust=True, progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        close = data["Close"]
    else:
        close = data.rename(columns={"Close":"Close"})
        close = close[["Close"]]
    close = close.dropna(how="all")
    close.index = pd.to_datetime(close.index)
    return close

def compute_returns(close_df):
    rets = close_df.pct_change().rename_axis("date").reset_index()
    rets["date"] = rets["date"].dt.date
    return rets

def newey_west_ols(y, X, lags=5):
    Xc = sm.add_constant(X)
    model = sm.OLS(y, Xc, missing="drop")
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags":lags})
    return res

def main():
    cfg = load_config()
    # tweets
    xlsx_candidates = [p for p in os.listdir(DATA_DIR) if p.lower().endswith(".xlsx")]
    if not xlsx_candidates:
        raise SystemExit(f"請把 Excel 放到 {DATA_DIR}/ ，例如 regional_banks_tweets_20251018_234433.xlsx")
    xlsx_path = os.path.join(DATA_DIR, sorted(xlsx_candidates)[0])
    print(f"[Info] 使用推文檔案：{xlsx_path}")

    df = read_tweets(xlsx_path)
    print(f"[Info] 原始推文數：{len(df):,}")
    df = apply_language_filter(df, cfg.get("languages", []))
    print(f"[Info] 語言過濾後：{len(df):,}")

    df = compute_vader_sentiment(df)
    if cfg.get("engagement_weight", True):
        df = apply_weights_and_caps(df, cfg.get("weight_cap_per_user_per_day", 20.0))
    else:
        df["weight"] = 1.0
    df = assign_rule_topics(df, cfg.get("topics", {}))

    daily, per_topic = aggregate_daily(df, cfg.get("winsor_lower",0.01), cfg.get("winsor_upper",0.99))
    daily.to_csv(os.path.join(OUT_DIR, "sentiment_daily.csv"), index=False)
    per_topic.to_csv(os.path.join(OUT_DIR, "sentiment_daily_by_topic.csv"), index=False)
    print(f"[OK] 已輸出：sentiment_daily.csv, sentiment_daily_by_topic.csv")

    # Hourly aggregation (NEW)
    hourly = aggregate_hourly(df, cfg.get("winsor_lower",0.01), cfg.get("winsor_upper",0.99))
    hourly.to_csv(os.path.join(OUT_DIR, "sentiment_hourly.csv"), index=False)
    print(f"[OK] 已輸出：sentiment_hourly.csv")

    # Topic ranking
    topic_rank = (per_topic
                  .groupby("topics", as_index=False)
                  .agg(mean_sent=("sent_mean","mean"),
                       neg_share=("neg_share","mean"),
                       n=("n","sum"))
                  .sort_values(["mean_sent","neg_share"], ascending=[True, False]))
    topic_rank.to_csv(os.path.join(TBL_DIR, "topic_sentiment_rank.csv"), index=False)

    # Event-window outputs (if configured)
    evt = cfg.get("event_date")
    if evt:
        evt_date = pd.to_datetime(evt).date()
        pre = int(cfg.get("pre_days", 10))
        post = int(cfg.get("post_days", 10))
        start = evt_date - pd.Timedelta(days=pre)
        end = evt_date + pd.Timedelta(days=post)
        window = daily[(daily["date"] >= start) & (daily["date"] <= end)].copy()
        window.to_csv(os.path.join(OUT_DIR, "sentiment_daily_event_window.csv"), index=False)
        before = daily[daily["date"] < evt_date]["sent_mean_w"].dropna()
        after = daily[daily["date"] >= evt_date]["sent_mean_w"].dropna()
        plt.figure()
        plt.hist(before, bins=30, alpha=0.7, label="Pre-Event")
        plt.hist(after, bins=30, alpha=0.7, label="Post-Event")
        plt.title("Sentiment Distribution: Pre vs Post Event")
        plt.xlabel("Weighted Sentiment"); plt.ylabel("Frequency")
        plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "sentiment_dist_pre_post.png"), dpi=160)
        plt.close()
        plt.figure()
        window.plot(x="date", y="sent_mean_w", kind="line", title="Event-Window Sentiment Trajectory")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "sentiment_trend_event_window.png"), dpi=160)
        plt.close()

    # market
    kre = cfg.get("kre_ticker","KRE")
    banks = cfg.get("bank_tickers", [])
    controls = cfg.get("controls", [])
    tickers = list(dict.fromkeys([kre] + banks + controls))
    print(f"[Info] 下載價格：{tickers}")
    closes = fetch_prices(tickers)
    closes.to_csv(os.path.join(OUT_DIR, "prices_close.csv"))
    rets = compute_returns(closes)
    rets.to_csv(os.path.join(OUT_DIR, "returns_daily.csv"), index=False)
    print(f"[OK] 已輸出：returns_daily.csv")

    # merge KRE (daily)
    kre_rets = rets[["date", kre]].rename(columns={kre:"r_kre"})
    merged = pd.merge(daily, kre_rets, on="date", how="inner").sort_values("date")
    merged["r_kre_next"] = merged["r_kre"].shift(-1)
    merged.to_csv(os.path.join(OUT_DIR, "merged_kre.csv"), index=False)

    # correlations (daily)
    corr_cols = ["sent_mean_w","sent_change","neg_share","n_tweets"]
    corr_df = merged[corr_cols + ["r_kre","r_kre_next"]].corr().round(3)
    corr_df.to_csv(os.path.join(TBL_DIR, "correlations_kre.csv"))

    # KRE regressions with controls (daily)
    tbl_rows = []
    ctrl_rets = rets[["date"] + [c for c in controls if c in rets.columns]].copy() if controls else rets[["date"]].copy()
    merged2 = pd.merge(merged, ctrl_rets, on="date", how="left")
    for dep, name in [("r_kre","Same-day (r_t)"), ("r_kre_next","Next-day (r_{t+1})")]:
        y = merged2[dep].replace([np.inf,-np.inf], np.nan).fillna(0.0)
        X = merged2[["sent_mean_w","sent_change","neg_share","n_tweets"] + [c for c in controls if c in merged2.columns]].copy()
        X = X.replace([np.inf,-np.inf], np.nan).fillna(0.0)
        res = newey_west_ols(y, X, lags=5)
        summ = {"model": name, "n_obs": int(res.nobs), "r2": float(res.rsquared)}
        for idx, b in res.params.items(): summ[f"beta_{idx}"] = float(b)
        for idx, t in res.tvalues.items(): summ[f"t_{idx}"] = float(t)
        tbl_rows.append(summ)
    pd.DataFrame(tbl_rows).to_csv(os.path.join(TBL_DIR, "regression_kre.csv"), index=False)
    print(f"[OK] 已輸出：regression_kre.csv")

    # per-bank regressions (daily)
    bank_tbl = []
    for tk in banks:
        if tk not in rets.columns: continue
        tk_rets = rets[["date", tk]].rename(columns={tk: "r"})
        mm = pd.merge(daily, tk_rets, on="date", how="inner").sort_values("date")
        mm["r_next"] = mm["r"].shift(-1)
        for dep, label in [("r","Same-day (r_t)"), ("r_next","Next-day (r_{t+1})")]:
            yb = mm[dep].replace([np.inf,-np.inf], np.nan).fillna(0.0)
            Xb = mm[["sent_mean_w","sent_change","neg_share","n_tweets"]].copy().replace([np.inf,-np.inf], np.nan).fillna(0.0)
            try:
                res_b = newey_west_ols(yb, Xb, lags=5)
                row = {"ticker": tk, "model": label, "n_obs": int(res_b.nobs), "r2": float(res_b.rsquared)}
                row.update({f"beta_{k}": float(v) for k, v in res_b.params.items()})
                row.update({f"t_{k}": float(v) for k, v in res_b.tvalues.items()})
                bank_tbl.append(row)
            except Exception:
                continue
    if bank_tbl:
        pd.DataFrame(bank_tbl).to_csv(os.path.join(TBL_DIR, "regression_banks.csv"), index=False)
        print(f"[OK] 已輸出：regression_banks.csv")

    # ===== Hourly merges and plots (NEW) =====
    # Map each hour to same-day and next-day daily returns
    hourly_m = pd.merge(hourly, kre_rets, on="date", how="inner").sort_values("hour")
    hourly_m["r_kre_next"] = hourly_m.groupby("date")["r_kre"].transform("first").shift(-1)
    # Save merged hourly
    hourly_m.to_csv(os.path.join(OUT_DIR, "merged_kre_hourly.csv"), index=False)
    # Correlations (hourly)
    hcorr = hourly_m[["sent_mean_w","sent_change","r_kre","r_kre_next"]].corr().round(3)
    hcorr.to_csv(os.path.join(TBL_DIR, "correlations_kre_hourly.csv"))
    # Simple HAC OLS (hourly) - use small lags (e.g., 8 hours)
    try:
        y_h = hourly_m["r_kre_next"].replace([np.inf,-np.inf], np.nan).fillna(0.0)
        X_h = hourly_m[["sent_mean_w","sent_change"]].copy().replace([np.inf,-np.inf], np.nan).fillna(0.0)
        res_h = newey_west_ols(y_h, X_h, lags=8)
        pd.DataFrame({
            "param": res_h.params.index,
            "beta": res_h.params.values,
            "t": res_h.tvalues.values
        }).to_csv(os.path.join(TBL_DIR, "regression_kre_hourly.csv"), index=False)
    except Exception:
        pass

    # ===== Figures =====
    os.makedirs(FIG_DIR, exist_ok=True)
    # Daily sentiment trend
    plt.figure()
    merged.plot(x="date", y="sent_mean_w", kind="line", title="Daily Sentiment (Weighted Mean)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "sentiment_trend.png"), dpi=160)
    plt.close()
    # Same-day dual-axis line
    fig, ax1 = plt.subplots()
    ax2 = ax1.twinx()
    ax1.plot(merged["date"], merged["sent_mean_w"], label="Sentiment (w-mean)")
    ax2.plot(merged["date"], merged["r_kre"], label="KRE Return (same-day)")
    ax1.set_title("Sentiment vs KRE Return (same-day; dual axis)")
    ax1.set_xlabel("date"); ax1.set_ylabel("Sentiment"); ax2.set_ylabel("Return")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "sentiment_vs_kre_dualaxis.png"), dpi=160)
    plt.close(fig)
    # Same-axis legacy
    plt.figure()
    merged.plot(x="date", y=["sent_mean_w","r_kre"], kind="line", title="Sentiment vs. KRE Return (same-day; levels)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "sentiment_vs_kre.png"), dpi=160)
    plt.close()
    # Next-day scatter (daily)
    plt.figure()
    plt.scatter(merged["sent_change"], merged["r_kre_next"], s=20, alpha=0.6)
    plt.title("Sentiment Change vs. Next-day KRE Return (Daily)")
    plt.xlabel("Sentiment Change (Δ)"); plt.ylabel("Next-day KRE Return")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "scatter_dsent_vs_kre_next.png"), dpi=160)
    plt.close()
    # Same-day scatter (daily)
    plt.figure()
    plt.scatter(merged["sent_mean_w"], merged["r_kre"], s=20, alpha=0.6)
    plt.title("Sentiment Level vs. Same-day KRE Return (Daily)")
    plt.xlabel("Sentiment (Weighted Mean)"); plt.ylabel("Same-day KRE Return")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "scatter_sent_vs_kre_same.png"), dpi=160)
    plt.close()
    # Hourly sentiment trend
    plt.figure()
    plt.plot(hourly["hour"], hourly["sent_mean_w"])
    plt.title("Hourly Sentiment (Weighted Mean)")
    plt.xlabel("hour"); plt.ylabel("Sentiment (w-mean)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "sentiment_trend_hourly.png"), dpi=160)
    plt.close()
    # Hourly same-day scatter (sent vs r_kre)
    plt.figure()
    plt.scatter(hourly_m["sent_mean_w"], hourly_m["r_kre"], s=10, alpha=0.5)
    plt.title("Hourly Sentiment Level vs Same-day KRE Return")
    plt.xlabel("Hourly Sentiment (w-mean)"); plt.ylabel("Same-day KRE Return")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "scatter_hourly_sent_vs_kre_same.png"), dpi=160)
    plt.close()
    # Hourly next-day scatter (Δsent vs r_{t+1})
    plt.figure()
    plt.scatter(hourly_m["sent_change"], hourly_m["r_kre_next"], s=10, alpha=0.5)
    plt.title("Hourly ΔSent vs Next-day KRE Return")
    plt.xlabel("Hourly Sentiment Change (Δ)"); plt.ylabel("Next-day KRE Return")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "scatter_hourly_dsent_vs_kre_next.png"), dpi=160)
    plt.close()

    print("[DONE] Pipeline v3 完成。請查看 reports/figures、reports/tables 與 outputs。")

if __name__ == "__main__":
    main()
