Regional Banks Sentiment — Quickstart (English)
Project Structure
regbank_sentiment_project/
  data/
  conf/
    config.yaml
  src/
    run_pipeline.py
    utils.py
  outputs/
  reports/
    figures/
    tables/
  requirements.txt

Put Your Data

Place your Excel file (e.g., regional_banks_tweets_20251018_234433.xlsx) into the data/ folder.

Setup

Windows

cd regbank_sentiment_project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('vader_lexicon')"


macOS/Linux

cd regbank_sentiment_project
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('vader_lexicon')"

Run
python src/run_pipeline.py

Key Outputs

outputs/sentiment_daily.csv

outputs/sentiment_daily_by_topic.csv

outputs/prices_close.csv

outputs/returns_daily.csv

outputs/merged_kre.csv

reports/tables/regression_kre.csv

reports/tables/regression_banks.csv

reports/tables/correlations_kre.csv

reports/tables/topic_sentiment_rank.csv

reports/figures/sentiment_trend.png

reports/figures/sentiment_vs_kre.png

reports/figures/scatter_dsent_vs_kre_next.png

(If event_date is set in conf/config.yaml)

outputs/sentiment_daily_event_window.csv

reports/figures/sentiment_dist_pre_post.png

reports/figures/sentiment_trend_event_window.png

(v2) Added Charts & Cleaner Warnings

New: reports/figures/scatter_sent_vs_kre_same.png (same-day scatter; more points)

New: reports/figures/sentiment_vs_kre_dualaxis.png (same-day dual-axis overlay; more readable)

Improved: Time parsing and groupby warnings (cleaner logs; results unchanged)

(v3) Hourly Analysis

New outputs: outputs/sentiment_hourly.csv, outputs/merged_kre_hourly.csv

New tables: reports/tables/correlations_kre_hourly.csv, reports/tables/regression_kre_hourly.csv

New figures: reports/figures/sentiment_trend_hourly.png, reports/figures/scatter_hourly_sent_vs_kre_same.png, reports/figures/scatter_hourly_dsent_vs_kre_next.png