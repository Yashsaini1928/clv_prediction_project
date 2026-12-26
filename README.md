# Customer Lifetime Value (CLV) Intelligence Studio — Netlify & Cloudflare Pages Edition

End-to-end Data Science & Machine Learning regression pipeline and **zero-backend static web application** predicting **Yearly Amount Spent (CLV)** from customer engagement metrics.

Converted from Streamlit (`app.py`) to a fast, responsive HTML/CSS/JS static app so it deploys directly on **Netlify** or **Cloudflare Pages** with zero server cold starts and persistent browser storage (`localStorage`).

## Project Structure
- `index.html`, `styles.css`, `app.js` — Interactive static web app (Real-Time Simulator, Campaign & ROI Lab, Customer Directory, Model Diagnostics & EDA, Saved Scenarios with CSV export).
- `data.js` — Bundled model weights (`model_artifacts.json`) and cleaned customer dataset (`ecommerce_customers.csv`) for instant client-side OLS inference.
- `netlify.toml`, `_redirects`, `_headers` — Pre-configured routing and security headers for both Netlify and Cloudflare Pages.
- `train_pipeline.py` & `build_web_data.py` — Python ML training pipeline and static web data exporter.
- `eda_target_distribution.png`, `eda_correlation_heatmap.png`, `eda_pairplot.png` — Exported EDA visuals displayed in the Diagnostics tab.

## Deploy to Netlify (2 Options)

### Option A: Drag-and-Drop (Fastest)
1. Go to [app.netlify.com/drop](https://app.netlify.com/drop).
2. Drag and drop this entire project folder onto the page — your site goes live in seconds.

### Option B: GitHub Auto-Deploy
1. Push these files to your GitHub repository (`Yashsaini1928/clv_prediction_project`).
2. In Netlify, click **Add new site → Import an existing project → GitHub** and select your repo.
3. `netlify.toml` auto-configures the build (`Build command`: empty, `Publish directory`: `.`). Click **Deploy site**.

## Deploy to Cloudflare Pages (2 Options)

### Option A: GitHub Auto-Deploy (Recommended)
1. Push these files to your GitHub repository.
2. In the Cloudflare Dashboard, open **Workers & Pages → Create → Pages → Connect to Git**.
3. Select your repository and use:
   - **Framework preset**: `None`
   - **Build command**: *(leave blank)*
   - **Build output directory**: `.`
4. Click **Save and Deploy**.

### Option B: Direct Upload or Wrangler CLI
- In Cloudflare Dashboard, choose **Workers & Pages → Create → Pages → Direct Upload** and upload this folder, **or** run:
```bash
npx wrangler pages deploy . --project-name clv-intelligence-studio
```

## Model Results Summary
- **Cleaned Dataset**: 489 records (3 missing `Time on App` values imputed with median; 11 outliers filtered via 1.5×IQR).
- **Intercept (Mean Baseline Spend)**: `$498.81`
- **Holdout Test Performance (20% Split)**: `R² = 0.9869` | `MAE = $7.22` | `RMSE = $9.05`

## Retraining the Model (Optional)
```bash
pip install -r requirements.txt
python train_pipeline.py
python build_web_data.py
```
