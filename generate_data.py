"""
generate_data.py
Synthetic, ANONYMOUS post-harvest records for the Bunawan post-harvest loss capstone.

!! Values are SIMULATED (not real farmer/MAO records). No personal identifiers are generated.
   Replace with your real CSV via the sidebar uploader in app.py.

Run:  python generate_data.py   ->  creates bunawan_postharvest.csv (300 rows)
Each row = one harvest lot.
"""
import numpy as np
import pandas as pd

# 10 barangays of Bunawan, Agusan del Sur.
# Number = ASSUMED loss multiplier (post-harvest facilities/practices). Not a real measurement.
BARANGAYS = {
    "Alegria": 1.05, "Bunawan Brook": 0.80, "Consuelo": 1.00, "Imelda": 0.90,
    "Libertad": 1.15, "Mambalili": 1.30, "Nueva Era": 0.85, "Poblacion": 0.75,
    "San Marcos": 1.05, "San Teodoro": 1.20,
}
CROPS = ["Rice", "Corn", "Banana", "Coconut", "Vegetables"]
DRYING = ["Sun Drying", "Mechanical Dryer", "None"]
STORAGE = ["Sack", "Warehouse", "Open Storage", "Cooperative Facility"]
HANDLING = ["Improved", "Standard", "Rough"]

# Assumed per-crop behaviour: base loss %, extra loss % per storage day, median harvest kg
BASE = {"Rice": 3.0, "Corn": 3.5, "Banana": 8.0, "Coconut": 4.0, "Vegetables": 10.0}
PER_DAY = {"Rice": 0.06, "Corn": 0.07, "Banana": 1.2, "Coconut": 0.08, "Vegetables": 1.8}
MEDIAN_KG = {"Rice": 2200, "Corn": 1800, "Banana": 1500, "Coconut": 800, "Vegetables": 400}
STORE_ADD = {"Sack": 0.5, "Warehouse": -0.5, "Open Storage": 4.0, "Cooperative Facility": -1.0}
DRY_ADD = {"Sun Drying": 0.0, "Mechanical Dryer": -1.0, "None": 3.0}
HAND_ADD = {"Improved": -0.8, "Standard": 0.0, "Rough": 1.8}


def generate_synthetic_data(n: int = 300, seed: int = 11, missing_rate: float = 0.02) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    periods = [f"{y}-{s}" for y in range(2021, 2026) for s in ("Wet", "Dry")]
    names = list(BARANGAYS)
    for _ in range(n):
        crop = rng.choice(CROPS, p=[0.40, 0.22, 0.14, 0.12, 0.12])
        fresh = crop in ("Banana", "Vegetables")
        brgy = rng.choice(names)
        period = rng.choice(periods)
        wet = period.endswith("Wet")

        vol = float(np.round(rng.lognormal(np.log(MEDIAN_KG[crop]), 0.5), 0))
        drying = "None" if fresh else rng.choice(DRYING, p=[0.60, 0.20, 0.20])
        storage = rng.choice(STORAGE, p=[0.10, 0.20, 0.50, 0.20] if fresh else [0.35, 0.20, 0.25, 0.20])
        handling = rng.choice(HANDLING, p=[0.25, 0.50, 0.25])

        # Storage duration (days) and moisture (%)
        if crop in ("Rice", "Corn"):
            dur = float(np.clip(rng.gamma(2.2, 22), 3, 200))
        elif crop == "Coconut":
            dur = float(np.clip(rng.gamma(2.0, 18), 3, 150))
        else:
            dur = float(rng.integers(1, 11 if crop == "Banana" else 8))
        if fresh:
            moist = float(np.clip(rng.normal(85, 4), 70, 95))
        else:
            mu, sd = {"Sun Drying": (14, 1.8), "Mechanical Dryer": (12.5, 1.0), "None": (17, 2.5)}[drying] if crop != "Coconut" \
                else {"Sun Drying": (9, 2), "Mechanical Dryer": (6.5, 1.5), "None": (18, 4)}[drying]
            moist = float(np.clip(rng.normal(mu + (1.0 if wet else 0), sd), 4, 28))

        # Loss % = base + storage + drying + handling + duration + excess moisture (+ noise)
        excess = 0.0
        if crop in ("Rice", "Corn"):
            excess = max(0.0, moist - 14) * 0.8
        elif crop == "Coconut":
            excess = max(0.0, moist - 8) * 0.9
        loss = BASE[crop] + STORE_ADD[storage] + (0 if fresh else DRY_ADD[drying]) + HAND_ADD[handling] \
            + PER_DAY[crop] * dur + excess + rng.normal(0, 1.5)
        loss = float(np.clip(loss * BARANGAYS[brgy], 0.3, 60))
        rows.append((brgy, period, crop, vol, drying, storage, round(dur), handling, round(moist, 1),
                     round(vol * loss / 100, 1)))

    df = pd.DataFrame(rows, columns=["barangay", "season_year", "crop_type", "harvest_volume_kg", "drying_method",
                                     "storage_type", "storage_duration_days", "handling_method",
                                     "moisture_level_percent", "volume_lost_kg"])
    # Inject a few random missing values (and 3 missing volume_lost_kg)
    for col in ["crop_type", "drying_method", "storage_type", "storage_duration_days", "handling_method",
                "moisture_level_percent", "harvest_volume_kg"]:
        idx = rng.choice(n, size=max(1, int(n * missing_rate)), replace=False)
        df.loc[idx, col] = np.nan
    df.loc[rng.choice(n, size=3, replace=False), "volume_lost_kg"] = np.nan
    return df


if __name__ == "__main__":
    data = generate_synthetic_data()
    data.to_csv("bunawan_postharvest.csv", index=False)
    print(f"Saved bunawan_postharvest.csv  shape={data.shape}")
