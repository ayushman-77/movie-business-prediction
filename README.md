# Box-Office & Rating Prediction for Regional Indian Cinema

A leakage-free machine learning and pattern recognition pipeline for predicting **box-office revenue**, **audience ratings**, and **market success tiers (Low / Medium / High)** for non-Hindi (regional) Indian films using pre-release TMDB metadata and noise-filtered YouTube trailer social signals.

---

## Why This Project?

Most movie box-office prediction studies focus on Hollywood or mainstream Hindi (Bollywood) cinema. Non-Hindi Indian cinema, spanning major South Indian industries (Telugu, Tamil, Malayalam, Kannada), mid-sized regional markets (Marathi, Bengali, Punjabi, Gujarati), and niche industries (Odia, Assamese, Bhojpuri, Tulu, Konkani, and others), exhibits very different budget scales, distribution footprints, and audience dynamics.

Building a reliable pre-release predictor for these markets requires solving three core challenges:
1. **Severe Data Sparsity:** Out of `23,952` released non-Hindi Indian films in the TMDB 930k corpus, only `2.88%` (`690` films) report box-office revenue, and median budgets vary by orders of magnitude across language tiers.
2. **Post-Release Target Leakage:** Public datasets expose post-release metrics (`popularity`, `vote_count`, `vote_average`, `revenue`). Using them as predictors, or computing studio/language averages across the full timeline, inflates offline accuracy and breaks real pre-release forecasting.
3. **Noisy Social Signals:** YouTube trailer comment sections for Indian films are heavily skewed by fan-war slogans, star-worship bait, copy-paste spam, and code-mixed regional slang (Tanglish, Tenglish, Hinglish), which standard sentiment models misread.

---

## How the Pipeline Works

1. **Data Loading & Language Stratification** ([`src/data_loader.py`](src/data_loader.py), [`src/config.py`](src/config.py))
   - Filters `32,320` released, non-adult Indian films from the TMDB 930k dataset (`8,368` Hindi and `23,952` non-Hindi).
   - Stratifies non-Hindi Indian languages into **Tier 1 (South)** (`te`, `ta`, `ml`, `kn`), **Tier 2 (Mid)** (`mr`, `bn`, `pa`, `gu`), and **Tier 3 (Niche)** (`or`, `as`, `bho`, `tcy`, `kok`, `mni`, `ne`, `ur`, `sa`, `sd`, `ks`, `mai`, `doi`, `sat`).

2. **Leakage-Free Feature Engineering & Causal Priors** ([`src/features.py`](src/features.py))
   - Strips all post-release columns from predictors and builds pre-release features: `log1p(budget)`, `has_budget`, `runtime`, release year/month, festival-release indicator, spoken-language count, overview length, top-10 genre flags, and one-hot language indicators.
   - Sorts films chronologically by `release_date_dt` and computes **strictly past-only** expanding smoothed priors for studio and language historical revenue and rating so no future film leaks into past predictions.

3. **YouTube Trailer Scraping, Noise Filtering & Regional Sentiment** ([`src/scraper.py`](src/scraper.py), [`src/noise_filter.py`](src/noise_filter.py), [`src/sentiment.py`](src/sentiment.py))
   - Scrapes official trailer metadata (`yt-dlp`) and popular comments (`youtube-comment-downloader`) into local JSON caches (`data/cache/trailers/`).
   - Removes URLs, spam, duplicates, short/emoji-only replies, and regex-matched fan-war/stan-bait patterns while tracking `fan_noise_ratio`, `substance_ratio`, and aspect mentions (`story`, `bgm`, `visuals`, `acting`).
   - Scores comments using a regional Indian cinema slang lexicon (e.g., `vera level`, `semma`, `kidu`, `pwoli`, `jhakaas`, `rod`, `cringe`, `lag`) optionally blended with multilingual XLM-RoBERTa (`cardiffnlp/twitter-xlm-roberta-base-sentiment`).

4. **Multi-Model Training, Evaluation & Persistence** ([`src/models.py`](src/models.py), [`scripts/run_pipeline.py`](scripts/run_pipeline.py))
   - Evaluates **15 regression models** (Revenue `log1p` and Rating `vote_average`), **10 tier classifiers** (Low / Medium / High from training tertiles), and **$K$-Means clustering** (automatic silhouette-based $K$ selection) on chronological 80/20 splits.
   - Persists trained model bundles to `models/*.joblib` and generates Markdown/JSON reports and charts in `reports/`.

---

## Results & Comparison Charts

### 1. Regression Model Comparison (Revenue & Rating)
On the chronological revenue benchmark (`n_train = 424`, `n_test = 106`), linear and regularized models outperform high-variance non-linear kernels and `kNN` because $\log_{1p}(\text{budget})$ and causal priors scale linearly with $\log_{1p}(\text{revenue})$. **`SVR (Linear)`** achieves the lowest `RMSE (log1p)` at **`2.9440`** (`R² = 0.7051`, `MdAPE = 90.57%`), closely followed by **`Stacking`** (`2.9583`, `R² = 0.7022`) and **`Ridge`** (`3.0446`, `R² = 0.6846`). For ratings (`n_train = 1060`, `n_test = 265`), **`ElasticNet`** (`RMSE = 0.9419`) and **`Stacking`** (`RMSE = 0.9490`, `Spearman r = 0.2278`) lead, reflecting that pre-release metadata alone carries modest signal for critical reception.

![Regression Model Comparison](reports/charts/regression_model_comparison.png)

### 2. Tier Classification Comparison (Low / Medium / High)
Discretizing targets into Low, Medium, and High tiers using training-set quantiles allows tree ensembles to capture non-linear budget and language-tier thresholds. **`XGBoost`** leads Revenue Tier classification with **`82.08%` accuracy** (`Macro-F1 = 0.6625`, `ROC-AUC = 0.9196`), followed by `Decision Tree` (`78.30%`) and `Random Forest` (`77.36%`). On Rating Tiers, `Decision Tree` (`42.26%`) and `Random Forest` (`40.00%`) achieve the highest accuracy.

![Tier Classification Comparison](reports/charts/classification_model_comparison.png)

### 3. Social Feature Ablation on Scraped Trailers
On the `34` revenue-labeled films with cached YouTube trailers, adding unfiltered (`raw`) social comment features increases `RMSE (log1p)` from `2.297` (`none`) to `4.312` due to fan-war noise and small-sample dimensionality. Applying domain-specific noise filtering (`filtered`) reduces `RMSE (log1p)` back down to **`3.861`** (and `MAE (log1p)` from `3.638` to `3.272`), demonstrating that cleaning fan-war and spam noise recovers meaningful signal.

![Social Feature Ablation](reports/charts/ablation_comparison.png)

*(Additionally, $K$-means segmentation selects $K = 2$ with silhouette `0.2184`, separating low-budget independent releases with median budget `$40,515` from mainstream commercial releases with median budget `$500,000`.)*

---

## Project Structure

```text
.
├── src/
│   ├── config.py          # Paths, language tiers, and leakage column definitions
│   ├── data_loader.py     # TMDB loading and Hindi / non-Hindi splitting
│   ├── eda.py             # Phase 1 exploratory data analysis
│   ├── scraper.py         # YouTube trailer metadata and comment scraper
│   ├── noise_filter.py    # Fan-war, stan-bait, spam, and duplicate filtering
│   ├── sentiment.py       # Regional slang lexicon + XLM-RoBERTa sentiment scoring
│   ├── features.py        # Leakage-free feature matrix and causal priors
│   ├── models.py          # Regression, classification, clustering, and persistence
│   └── charts.py          # Comparison chart generator
├── scripts/
│   ├── run_phase1_eda.py  # Generate Phase 1 EDA reports
│   ├── run_scrape.py      # Scrape stratified sample of YouTube trailers & comments
│   ├── run_pipeline.py    # Full EDA, training, evaluation, model saving, and charts
│   └── predict.py         # Run sample revenue, rating, and tier predictions
├── tests/                 # Unit and end-to-end tests (pytest)
├── reports/               # Generated EDA, evaluation reports, and charts
├── models/                # Saved .joblib model bundles (generated by run_pipeline.py)
└── pyproject.toml
```

---

## How to Run

1. **Run the full pipeline** (EDA + training + evaluation + model saving + charts):
   ```powershell
   # Fast mode (uses regional slang lexicon for scraped comments)
   python scripts/run_pipeline.py --fast

   # Full mode (includes XLM-RoBERTa transformer sentiment on CPU)
   python scripts/run_pipeline.py
   ```
2. **Run sample predictions** using the saved `.joblib` bundles:
   ```powershell
   python scripts/predict.py
   ```
3. **Optional standalone stages & tests:**
   ```powershell
   python scripts/run_phase1_eda.py   # Phase 1 EDA only
   python scripts/run_scrape.py       # Scrape YouTube trailers & comments
   python -m src.charts               # Regenerate charts from reports/model_evaluation.json
   pytest -v                          # Run unit tests
   ```
