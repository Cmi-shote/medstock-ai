# MedStock AI

**Right supplies, right time, less waste.**
AI demand forecasting for clinic medical supplies. Built for the **10Alytics Global Hackathon 2026**, under **SDG 12 (Responsible Consumption and Production)**, Health track.

> **Live prototype:** [https://cmi-shote.github.io/medstock-ai/app/](https://cmi-shote.github.io/medstock-ai/app/) (see [Deployment](#deployment))

---

## The problem

The Health track asks: *How can healthcare providers increase patient capacity and improve the availability of essential medical supplies while reducing resource wastage, unnecessary procurement, and the environmental impact of healthcare operations?*

Many primary health clinics order supplies on a fixed schedule from last year's average consumption. That approach misses seasonal peaks (malaria, diarrhoea) and outbreaks, so clinics run out when patients need care most. After the peak, they hold too much stock, and short-shelf-life items such as oxytocin expire on the shelf. The result is wasted medicine, wasted money, extra medical waste, and patients turned away.

## The solution

MedStock AI gives a clinic store manager four screens on a phone:

| Screen | What it does |
|---|---|
| **Today** | Flags items about to run out, over-stocked, or at risk of expiry, ranked by urgency. Tap an item for its demand chart, 4-week forecast, batches and a plain-language reason. |
| **AI order** | A suggested weekly order sized from the forecast plus a safety buffer, capped at what the clinic can use before expiry. The manager can adjust and approve it. |
| **Share** | Moves surplus stock from one clinic to a nearby clinic that is about to run out, instead of buying new stock. |
| **Impact** | A 12-month back-test of current practice vs MedStock AI. |

## Results (12-month back-test, 8 clinics × 20 essential items)

| Metric | Current practice | MedStock AI | Change |
|---|---:|---:|---:|
| Units expired (waste) | 448 | 5 | **−99%** |
| Average stock held (units) | 38,397 | 9,800 | **−74%** |
| Item-weeks with a stockout | 249 | 168 | **−33%** |
| Units lost to stockouts | 8,239 | 7,319 | −11% |
| Units procured | 209,478 | 204,026 | −2.6% |
| Patient demand met (fill rate) | 96.4% | 96.8% | +0.4 pts |

So MedStock AI served **920 more units to patients** while buying less and holding **a quarter of the stock**. That frees money and shelf space, reduces cold-chain load, and almost removes expiry waste.

Forecast accuracy on the 12-month test period (weekly WAPE, lower is better): AI model **31.6%**, last-year-average method 33.0%, last-week method 39.4%. Most of the gain comes from ordering little and often from a forecast with an expiry cap, not only from forecast accuracy.

### Important: data and assumptions

- **Clinic consumption data is simulated.** No public dataset gives weekly, clinic-level stock and consumption with batch expiry for primary health clinics, so we simulated one. It includes clinic size, seasonality (malaria peak Jul–Oct, diarrhoea in the rainy season, respiratory illness in harmattan), 5% yearly growth, random outbreaks and noise.
- **Item names** are common essential-medicine and consumable items. **Unit costs and remaining shelf life on delivery are illustrative assumptions** (`data/items.csv`).
- Both policies face the **same demand, the same 2-week delivery time and the same shelf life**, so the comparison is fair. The absolute numbers are estimates and should be validated with real clinic data in a pilot.

## How it works

```
weekly consumption ──► features (lags, rolling means, season, clinic, item)
                       │
                       ▼
          Gradient boosting model (Poisson loss), one model for all 160 series
                       │
                       ▼
   forecast next weeks ──► order-up-to level = forecast × (lead time + review) + safety buffer
                       │     capped at what can be used before expiry, ignoring stock that expires first
                       ▼
     alerts (stockout / overstock / expiry)  ·  suggested order  ·  clinic-to-clinic transfers
```

- **Current practice (baseline):** order every 13 weeks, topping up to 17 weeks (about 4 months) of last year's average weekly use.
- **MedStock AI:** order weekly; target ~98% service level; first-expiry-first-out issuing.

## Repository structure

```
medstock-ai/
├── index.html                  # redirect to the app (for GitHub Pages)
├── app/
│   ├── index.html              # the prototype (single file, data inlined, works offline)
│   ├── template.html           # app source before data is inlined
│   └── data.json               # model outputs used by the app
├── data/
│   ├── weekly_demand_simulated.csv
│   ├── items.csv               # items, assumed unit costs and shelf lives
│   ├── clinics.csv
│   └── backtest_results.csv    # per clinic-item results for both policies
├── notebooks/
│   └── medstock_ai.ipynb       # data, EDA, model, back-test, app export (executed)
├── scripts/
│   ├── pipeline.py             # same code as the notebook, as a script
│   ├── to_notebook.py          # builds the notebook from pipeline.py
│   └── build_app.py            # inlines data.json into app/index.html
└── deck/MedStock_AI_pitch.pdf
```

## Run it yourself

```bash
pip install numpy pandas scikit-learn
python scripts/pipeline.py      # regenerates data/, app/data.json
python scripts/build_app.py     # rebuilds app/index.html
```

Then open `app/index.html` in any browser. No server or internet is needed.

To re-run the notebook: `jupyter nbconvert --to notebook --execute --inplace notebooks/medstock_ai.ipynb`

## Deployment

The app is one static HTML file, so GitHub Pages hosts it for free:

1. Push this folder to a **public** GitHub repository named `medstock-ai`.
2. Go to **Settings → Pages**. Under *Build and deployment*, choose **Deploy from a branch**, branch `main`, folder `/ (root)`. Save.
3. After about a minute the app is live at `https://<your-github-username>.github.io/medstock-ai/`. The root `index.html` redirects to `app/`.

## Scaling path

1. **Pilot:** connect to the clinic's existing stock records (paper stock cards photographed, DHIS2/LMIS exports, or a simple entry form) for 3 months, and compare against the clinic's own history.
2. **State level:** the same global model covers many clinics at once. Transfers become more valuable as more clinics join.
3. **Offline-first mobile app** for clinics with poor connectivity, syncing when online.
4. **Sell online (future):** community pharmacies list medicines on delivery apps (for example, Glovo and Chowdeck in Nigeria), and today those listings are kept up to date by hand. MedStock AI already knows live stock for every item, so it can keep those listings accurate:
   - **Glovo:** retail partners can update stock and prices with a CSV file or, for integrated partners, the Stock & Price API ([Glovo Q-Commerce integrations](https://qcommerce-integrations.glovoapp.com)). MedStock AI would generate that file or call the API.
   - **Chowdeck:** vendors update items and stock status in the Vendor Dashboard ([Chowdeck vendor guide](https://help.chowdeck.com/en/articles/8874019-how-do-i-navigate-the-vendor-dashboard)). MedStock AI would provide a daily stock list until an integration is available.
   - Result: fewer orders for out-of-stock medicines, fewer cancelled orders and wasted delivery trips. A live integration needs partner access from each platform, so this is on the roadmap and not in the prototype.

## Team

Solo entry: **Similoluwa Shote** (Android Developer). Data, model, app, deck and video.

Hashtags: #10AlyticsGlobalHackaton #SDG12 #10AlyticsHackathon2026
