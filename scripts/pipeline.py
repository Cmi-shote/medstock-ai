# %% [markdown]
# # MedStock AI: forecasting clinic supply demand to cut waste and stockouts
# **10Alytics Global Hackathon 2026 · SDG 12 · Health track**
#
# This notebook builds the data, trains the demand-forecasting model, and back-tests two ordering policies over 12 months:
#
# 1. **Current practice (baseline):** quarterly orders topped up to 4 months of last year's average monthly consumption (AMC). No expiry awareness.
# 2. **MedStock AI:** weekly orders sized from a machine-learning demand forecast, with a safety buffer and an expiry-aware cap.
#
# **Data note:** Clinic consumption data is **simulated** (see Section 1). Item names come from common essential-medicine lists. Unit costs and shelf lives are **illustrative assumptions**, listed in `data/items.csv`. The same simulated world is used for both policies, so the comparison is fair, but the absolute numbers are estimates, not observed results.

# %%
import json, os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
DATA = os.path.join(ROOT, "data")
APP = os.path.join(ROOT, "app")
os.makedirs(DATA, exist_ok=True)
rng = np.random.default_rng(12)

# %% [markdown]
# ## 1. Simulated data
# 8 primary health clinics × 20 essential items × 156 weeks (Dec 2023 to Nov 2026).
# Demand includes clinic size, seasonality (malaria peak Jul–Oct, diarrhoea in the rainy season, respiratory infections in harmattan), 5% yearly growth, random outbreaks and Poisson noise.

# %%
items = pd.DataFrame([
    # id, name, unit, base weekly demand, unit cost USD (assumed), shelf life left on delivery (weeks, assumed), season
    ("ACT", "Artemether-Lumefantrine 20/120mg", "pack of 24", 30, 1.20, 52, "malaria"),
    ("RDT", "Malaria rapid diagnostic test", "test", 45, 0.45, 39, "malaria"),
    ("PCM", "Paracetamol 500mg", "strip of 10", 60, 0.15, 104, "malaria_mild"),
    ("AMX", "Amoxicillin 250mg dispersible", "pack of 10", 25, 0.40, 78, "respiratory"),
    ("ORS", "Oral rehydration salts", "sachet", 35, 0.10, 52, "diarrhoea"),
    ("ZNC", "Zinc 20mg", "pack of 10", 20, 0.30, 52, "diarrhoea"),
    ("OXY", "Oxytocin 10IU", "ampoule", 6, 0.35, 13, "none"),
    ("MGS", "Magnesium sulfate 50%", "ampoule", 3, 0.60, 52, "none"),
    ("FEF", "Ferrous sulfate + folic acid", "strip", 30, 0.08, 78, "none"),
    ("MTZ", "Metronidazole 200mg", "strip", 15, 0.12, 78, "diarrhoea"),
    ("CTX", "Cotrimoxazole 480mg", "strip", 12, 0.15, 78, "none"),
    ("CIP", "Ciprofloxacin 500mg", "strip", 8, 0.25, 78, "none"),
    ("IBU", "Ibuprofen 400mg", "strip", 20, 0.12, 104, "none"),
    ("RL", "Ringer's lactate 500ml", "bag", 8, 0.90, 52, "malaria"),
    ("GLV", "Examination gloves", "box of 100", 4, 5.00, 156, "none"),
    ("SYR", "Syringe 5ml with needle", "piece", 50, 0.06, 156, "none"),
    ("CHX", "Chlorhexidine 7.1% gel", "tube", 4, 0.80, 26, "none"),
    ("SP", "Sulfadoxine-pyrimethamine (IPTp)", "pack of 3", 10, 0.30, 52, "none"),
    ("ALB", "Albendazole 400mg", "tablet", 10, 0.05, 78, "none"),
    ("GEN", "Gentamicin 80mg", "ampoule", 5, 0.20, 52, "none"),
], columns=["item_id", "item_name", "unit", "base_weekly", "unit_cost_usd", "shelf_weeks", "season"])

clinics = pd.DataFrame({
    "clinic_id": list("ABCDEFGH"),
    "clinic_name": [f"Clinic {c}" for c in "ABCDEFGH"],
    "size_factor": [1.8, 1.4, 1.2, 1.0, 0.9, 0.7, 0.6, 0.5],
})

N_WEEKS = 156
weeks = pd.date_range("2023-12-04", periods=N_WEEKS, freq="W-MON")
woy = np.array([d.isocalendar()[1] for d in weeks])

def bump(w, centre, width, height):
    d = np.minimum(np.abs(w - centre), 52 - np.abs(w - centre))
    return 1 + height * np.exp(-(d / width) ** 2)

season_curves = {
    "malaria": bump(woy, 36, 6, 0.9),
    "malaria_mild": bump(woy, 36, 6, 0.35),
    "diarrhoea": bump(woy, 26, 7, 0.6),
    "respiratory": bump(woy, 3, 5, 0.5),
    "none": np.ones(N_WEEKS),
}

rows = []
for _, c in clinics.iterrows():
    for _, it in items.iterrows():
        trend = 1.05 ** (np.arange(N_WEEKS) / 52)
        lam = it.base_weekly * c.size_factor * season_curves[it.season] * trend
        lam = lam * rng.lognormal(0, 0.25, N_WEEKS)  # week-to-week drift
        # outbreaks: ~3 per series over 3 years, 2-3 weeks of 2.5x demand
        for _ in range(rng.poisson(3)):
            s = rng.integers(0, N_WEEKS - 3)
            lam[s:s + rng.integers(2, 4)] *= 2.5
        demand = rng.poisson(lam)
        rows.append(pd.DataFrame({"week": weeks, "clinic_id": c.clinic_id, "item_id": it.item_id, "demand": demand}))
demand = pd.concat(rows, ignore_index=True)
items.to_csv(os.path.join(DATA, "items.csv"), index=False)
clinics.to_csv(os.path.join(DATA, "clinics.csv"), index=False)
demand.to_csv(os.path.join(DATA, "weekly_demand_simulated.csv"), index=False)
print(demand.shape)
demand.head()

# %% [markdown]
# ## 2. Exploratory look

# %%
tot = demand.merge(items[["item_id", "season"]]).groupby(["week", "season"]).demand.sum().unstack()
print(tot.resample("QS").sum().astype(int).tail(8))
print("\nShare of demand by item (top 8):")
print((demand.groupby("item_id").demand.sum() / demand.demand.sum()).sort_values(ascending=False).head(8).round(3))

# %% [markdown]
# ## 3. Feature engineering and model
# One global gradient-boosting model across all 160 clinic-item series. Features: lags (1–4, 52 weeks), rolling means, week-of-year (sin/cos), clinic and item codes.
# Train: first 104 weeks. Test: last 52 weeks (one-step-ahead).

# %%
FEATS = ["lag1", "lag2", "lag3", "lag4", "lag52", "roll4", "roll8", "roll13", "woy_sin", "woy_cos", "clinic_code", "item_code"]

def add_features(df):
    df = df.sort_values(["clinic_id", "item_id", "week"]).copy()
    g = df.groupby(["clinic_id", "item_id"]).demand
    for l in [1, 2, 3, 4, 52]:
        df[f"lag{l}"] = g.shift(l)
    for r in [4, 8, 13]:
        df[f"roll{r}"] = g.transform(lambda s: s.shift(1).rolling(r).mean())
    w = df.week.dt.isocalendar().week.astype(int)
    df["woy_sin"] = np.sin(2 * np.pi * w / 52)
    df["woy_cos"] = np.cos(2 * np.pi * w / 52)
    df["clinic_code"] = df.clinic_id.map({c: i for i, c in enumerate(clinics.clinic_id)})
    df["item_code"] = df.item_id.map({c: i for i, c in enumerate(items.item_id)})
    return df

feat = add_features(demand)
split = weeks[104]
train = feat[(feat.week < split)].dropna(subset=FEATS)
test = feat[feat.week >= split].copy()

# Poisson loss suits count data (weekly units) and keeps forecasts unbiased
model = HistGradientBoostingRegressor(loss="poisson", max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                      categorical_features=[FEATS.index("clinic_code"), FEATS.index("item_code")],
                                      random_state=0)
model.fit(train[FEATS], train.demand)
test["pred"] = model.predict(test[FEATS]).clip(0)
test["naive"] = test.groupby(["clinic_id", "item_id"]).demand.transform(lambda s: s.shift(1)).fillna(test.lag1)
# "current practice" estimate = last year's average weekly consumption (what AMC-based ordering uses)
amc = feat.groupby(["clinic_id", "item_id"]).demand.transform(lambda s: s.shift(1).rolling(52).mean())
test["amc"] = amc.loc[test.index]

def wape(y, p):
    return float(np.abs(y - p).sum() / y.sum())

metrics = {
    "wape_model": wape(test.demand, test.pred),
    "wape_amc": wape(test.demand, test.amc),
    "wape_last_week": wape(test.demand, test.lag1),
}
metrics["error_reduction_vs_amc"] = 1 - metrics["wape_model"] / metrics["wape_amc"]
print({k: round(v, 3) for k, v in metrics.items()})

# %%
train["fit"] = model.predict(train[FEATS])
sigma = (train.assign(res=train.demand - train.fit).groupby(["clinic_id", "item_id"]).res.std()).rename("sigma")

# %% [markdown]
# ## 4. Back-test: current practice vs MedStock AI (last 52 weeks)
# Both policies start with the same stock, face the same demand, the same 1-week delivery lead time and the same remaining shelf life on delivery. Stock is issued first-expiry-first-out (FEFO). Unmet demand is counted as a stockout (patients turned away or sent elsewhere).

# %%
LEAD = 2   # weeks from order to delivery (same for both policies)
Z = 2.05   # safety buffer for ~98% target service level
item_idx = items.set_index("item_id")

def simulate(cid, iid, policy):
    s = test[(test.clinic_id == cid) & (test.item_id == iid)].sort_values("week")
    d = s.demand.to_numpy(); pred = s.pred.to_numpy(); amc_w = s.amc.to_numpy()
    shelf = int(item_idx.loc[iid, "shelf_weeks"]); cost = item_idx.loc[iid, "unit_cost_usd"]
    sig = float(sigma.loc[(cid, iid)])
    T = len(d)
    # starting stock: 8 weeks of average demand, expiries spread over the shelf life
    start_q = int(round(amc_w[0] * 8))
    batches = [[start_q // 4, int(shelf * f)] for f in (0.25, 0.5, 0.75, 1.0)]  # [qty, expiry_week]
    pipeline = {}
    out = dict(expired=0, lost=0, served=0, ordered=0, stock_weeks=0, stockout_weeks=0, inv_sum=0)
    for t in range(T):
        if t in pipeline:
            batches.append([pipeline.pop(t), t + shelf])
        # expiry
        for b in batches:
            if b[1] <= t and b[0] > 0:
                out["expired"] += b[0]; b[0] = 0
        batches = [b for b in batches if b[0] > 0]
        batches.sort(key=lambda b: b[1])
        # issue FEFO
        need = d[t]
        for b in batches:
            take = min(b[0], need); b[0] -= take; need -= take
            if need == 0: break
        out["served"] += d[t] - need; out["lost"] += need
        out["stockout_weeks"] += int(need > 0)
        batches = [b for b in batches if b[0] > 0]
        on_hand = sum(b[0] for b in batches)
        out["inv_sum"] += on_hand
        on_order = sum(pipeline.values())
        # ordering
        q = 0
        if policy == "baseline" and t % 13 == 0:
            S = amc_w[t] * 17  # top up to ~4 months of last year's average
            q = max(0, S - on_hand - on_order)
        elif policy == "ai":
            R = 1
            rate = pred[t]
            S = rate * (LEAD + R) + Z * sig * np.sqrt(LEAD + R)
            usable = sum(b[0] for b in batches if b[1] > t + LEAD + R)  # ignore stock that will expire first
            q = max(0, S - usable - on_order)
            q = min(q, rate * shelf * 0.8)  # never order more than can be used before expiry
        q = int(np.ceil(q))
        if q > 0:
            pipeline[t + LEAD] = pipeline.get(t + LEAD, 0) + q
            out["ordered"] += q
    out["demand"] = int(d.sum())
    out["expired_usd"] = out["expired"] * cost
    out["lost_usd"] = out["lost"] * cost
    out["ordered_usd"] = out["ordered"] * cost
    out["avg_inventory"] = out["inv_sum"] / T
    return out

res = []
for cid in clinics.clinic_id:
    for iid in items.item_id:
        for pol in ["baseline", "ai"]:
            r = simulate(cid, iid, pol); r.update(clinic_id=cid, item_id=iid, policy=pol); res.append(r)
bt = pd.DataFrame(res)
summary = bt.groupby("policy")[["demand", "served", "lost", "expired", "expired_usd", "ordered", "ordered_usd", "stockout_weeks", "avg_inventory"]].sum()
summary["fill_rate"] = summary.served / summary.demand
summary["stockout_week_share"] = summary.stockout_weeks / (len(clinics) * len(items) * 52)
summary.T.round(3)

# %%
b, a = summary.loc["baseline"], summary.loc["ai"]
impact = {
    "expired_units_baseline": int(b.expired), "expired_units_ai": int(a.expired),
    "expired_usd_baseline": round(float(b.expired_usd), 2), "expired_usd_ai": round(float(a.expired_usd), 2),
    "expiry_reduction": round(1 - a.expired / b.expired, 3),
    "lost_units_baseline": int(b.lost), "lost_units_ai": int(a.lost),
    "stockout_reduction": round(1 - a.lost / b.lost, 3),
    "fill_rate_baseline": round(float(b.fill_rate), 3), "fill_rate_ai": round(float(a.fill_rate), 3),
    "extra_units_served": int(a.served - b.served),
    "stockout_weeks_baseline": int(b.stockout_weeks), "stockout_weeks_ai": int(a.stockout_weeks),
    "ordered_units_baseline": int(b.ordered), "ordered_units_ai": int(a.ordered),
    "procurement_usd_baseline": round(float(b.ordered_usd), 2), "procurement_usd_ai": round(float(a.ordered_usd), 2),
    "procurement_reduction": round(1 - a.ordered_usd / b.ordered_usd, 3),
    "avg_inventory_baseline": round(float(b.avg_inventory), 0), "avg_inventory_ai": round(float(a.avg_inventory), 0),
    "inventory_reduction": round(1 - a.avg_inventory / b.avg_inventory, 3),
}
print(json.dumps(impact, indent=1))

# %% [markdown]
# ## 5. Snapshot for the app: "today" at each clinic under current practice
# We take the end state of the current-practice simulation as each clinic's stock today, forecast the next 4 weeks with the model (recursive), and generate:
# - **Stockout risk:** weeks of cover below 2
# - **Expiry risk:** units that will expire before the forecast demand can use them
# - **Suggested order** from the MedStock AI policy
# - **Transfers:** move at-risk stock from clinics with surplus to clinics about to run out

# %%
def end_state(cid, iid):
    s = test[(test.clinic_id == cid) & (test.item_id == iid)].sort_values("week")
    d = s.demand.to_numpy(); amc_w = s.amc.to_numpy()
    shelf = int(item_idx.loc[iid, "shelf_weeks"]); T = len(d)
    start_q = int(round(amc_w[0] * 8))
    batches = [[start_q // 4, int(shelf * f)] for f in (0.25, 0.5, 0.75, 1.0)]
    pipeline = {}
    for t in range(T):
        if t in pipeline: batches.append([pipeline.pop(t), t + shelf])
        batches = [b for b in batches if b[1] > t and b[0] > 0]; batches.sort(key=lambda b: b[1])
        need = d[t]
        for b in batches:
            take = min(b[0], need); b[0] -= take; need -= take
            if need == 0: break
        batches = [b for b in batches if b[0] > 0]
        if t % 13 == 0:
            q = max(0, amc_w[t] * 17 - sum(b[0] for b in batches) - sum(pipeline.values()))
            if q > 0: pipeline[t + LEAD] = pipeline.get(t + LEAD, 0) + int(np.ceil(q))
    # returns batches with expiry as weeks from today
    return [(int(b[0]), int(b[1] - (T - 1))) for b in batches], sum(pipeline.values())

def forecast_ahead(cid, iid, h=4):
    hist = demand[(demand.clinic_id == cid) & (demand.item_id == iid)].sort_values("week")[["week", "demand"]].copy()
    hist["clinic_id"], hist["item_id"] = cid, iid
    preds = []
    for k in range(h):
        nxt = hist.week.iloc[-1] + pd.Timedelta(weeks=1)
        tmp = pd.concat([hist, pd.DataFrame({"week": [nxt], "demand": [np.nan], "clinic_id": [cid], "item_id": [iid]})], ignore_index=True)
        f = add_features(tmp).iloc[-1:]
        p = float(model.predict(f[FEATS])[0]); p = max(p, 0)
        preds.append(p)
        hist = pd.concat([hist, pd.DataFrame({"week": [nxt], "demand": [p], "clinic_id": [cid], "item_id": [iid]})], ignore_index=True)
    return preds

today = weeks[-1] + pd.Timedelta(weeks=1)
snap = []
for cid in clinics.clinic_id:
    for iid in items.item_id:
        batches, incoming = end_state(cid, iid)
        fc = forecast_ahead(cid, iid)
        rate = float(np.mean(fc))
        on_hand = sum(q for q, _ in batches)
        # expiry risk: walk batches FEFO against forecast demand
        at_risk = 0; consumed_until = 0.0
        for q, e in sorted(batches, key=lambda x: x[1]):
            can_use = max(0.0, rate * e - consumed_until)
            use = min(q, can_use); at_risk += q - use; consumed_until += use
        sig = float(sigma.loc[(cid, iid)]); shelf = int(item_idx.loc[iid, "shelf_weeks"])
        usable = sum(q for q, e in batches if e > LEAD + 1)
        S = rate * (LEAD + 1) + Z * sig * np.sqrt(LEAD + 1)
        order = int(np.ceil(min(max(0, S - usable - incoming), rate * shelf * 0.8)))
        cover = on_hand / rate if rate > 0 else 99
        hist = demand[(demand.clinic_id == cid) & (demand.item_id == iid)].sort_values("week").tail(26)
        fit = test[(test.clinic_id == cid) & (test.item_id == iid)].sort_values("week").tail(26)
        snap.append(dict(
            clinic_id=cid, item_id=iid, on_hand=int(on_hand), incoming=int(incoming),
            batches=[{"qty": q, "expires_in_weeks": e} for q, e in sorted(batches, key=lambda x: x[1])],
            forecast=[round(x, 1) for x in fc], weekly_rate=round(rate, 1),
            weeks_cover=round(min(cover, 99), 1), expiry_risk_units=int(round(at_risk)),
            expiry_risk_usd=round(at_risk * float(item_idx.loc[iid, "unit_cost_usd"]), 2),
            suggested_order=order, stockout_risk=bool(cover < 2),
            history=[int(x) for x in hist.demand], history_pred=[round(float(x), 1) for x in fit.pred],
        ))
snap_df = pd.DataFrame(snap)

# transfers: move surplus stock (more than 8 weeks of cover, or at risk of expiry) to clinics about to run out of the same item
snap_df["surplus"] = [max(int(r.on_hand - r.weekly_rate * 8), int(r.expiry_risk_units), 0) for r in snap_df.itertuples()]
transfers = []
for iid, g in snap_df.groupby("item_id"):
    takers = g[g.stockout_risk].sort_values("weeks_cover")
    for _, tk in takers.iterrows():
        need = int(np.ceil(tk.weekly_rate * (LEAD + 2) - tk.on_hand))
        for di in snap_df[(snap_df.item_id == iid) & (snap_df.surplus > 0)].sort_values("surplus", ascending=False).index:
            if need <= 0: break
            q = min(need, int(snap_df.loc[di, "surplus"]))
            transfers.append(dict(item_id=iid, from_clinic=snap_df.loc[di, "clinic_id"], to_clinic=tk.clinic_id, qty=int(q),
                                  value_usd=round(q * float(item_idx.loc[iid, "unit_cost_usd"]), 2)))
            snap_df.loc[di, "surplus"] -= q; need -= q
for r in snap:
    r["overstock"] = bool(r["weeks_cover"] > 12)
print(f"Stockout-risk lines: {int(snap_df.stockout_risk.sum())}, overstock lines: {sum(r['overstock'] for r in snap)}, expiry-risk lines: {int((snap_df.expiry_risk_units>0).sum())}, transfers: {len(transfers)}")

# %%
per_clinic = bt.pivot_table(index="clinic_id", columns="policy", values=["expired_usd", "lost", "served", "demand"], aggfunc="sum")
clinic_impact = {cid: {
    "expired_usd_baseline": round(float(per_clinic.loc[cid, ("expired_usd", "baseline")]), 2),
    "expired_usd_ai": round(float(per_clinic.loc[cid, ("expired_usd", "ai")]), 2),
    "fill_rate_baseline": round(float(per_clinic.loc[cid, ("served", "baseline")] / per_clinic.loc[cid, ("demand", "baseline")]), 3),
    "fill_rate_ai": round(float(per_clinic.loc[cid, ("served", "ai")] / per_clinic.loc[cid, ("demand", "ai")]), 3),
} for cid in clinics.clinic_id}

monthly = test.assign(month=test.week.dt.to_period("M").astype(str)).groupby(["month", "week"])[["demand", "pred", "amc"]].sum().groupby("month").mean().round(0)

payload = {
    "generated_for": str(today.date()),
    "data_note": "Simulated clinic data. Unit costs and shelf lives are illustrative assumptions.",
    "items": items.drop(columns=["base_weekly"]).to_dict("records"),
    "clinics": clinics.drop(columns=["size_factor"]).to_dict("records"),
    "snapshot": pd.DataFrame(snap).to_dict("records"),
    "transfers": transfers,
    "impact": impact, "clinic_impact": clinic_impact,
    "model": {k: round(v, 3) for k, v in metrics.items()},
    "monthly_test": {"months": list(monthly.index), "actual": monthly.demand.tolist(), "model": monthly.pred.tolist(), "amc": monthly.amc.tolist()},
}
with open(os.path.join(APP, "data.json"), "w") as f:
    json.dump(payload, f)
bt.to_csv(os.path.join(DATA, "backtest_results.csv"), index=False)
print("saved app/data.json")
