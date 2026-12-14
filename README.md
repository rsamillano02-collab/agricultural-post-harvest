# Bunawan Post-Harvest Loss & Storage Monitoring Dashboard

Files: app.py, generate_data.py, requirements.txt, bunawan_postharvest.csv (SYNTHETIC, anonymous demo data).

## Run locally
1. Install Python 3.10+ and open a terminal in this folder.
2. python -m venv .venv
   - Windows: .venv\Scripts\activate
   - Mac/Linux: source .venv/bin/activate
3. pip install -r requirements.txt
4. (Optional) python generate_data.py   # recreates the 300-row synthetic CSV
5. streamlit run app.py                 # opens http://localhost:8501

## Use your real data
Upload your CSV in the sidebar. Required columns (exact names):
barangay, season_year (e.g. 2023-Wet), crop_type (rice, corn, banana, coconut, vegetables), harvest_volume_kg,
drying_method (sun drying / mechanical dryer / none), storage_type (sack / warehouse / open storage /
cooperative facility), storage_duration_days, handling_method, moisture_level_percent, volume_lost_kg.
Remove names and contact details BEFORE using the file. Or replace bunawan_postharvest.csv with your file.

Settings in the sidebar: loss-level cut-offs (default Low < 6%, High >= 14%) and the storage alert limits per crop
(ASSUMED defaults - confirm with MAO / PHilMech guidance).

## Deploy on Streamlit Community Cloud
1. Create a GitHub account and a new PUBLIC repository (e.g. bunawan-postharvest-dss).
2. Upload app.py, generate_data.py, requirements.txt, bunawan_postharvest.csv (synthetic only!).
   Never push real records to a public repo - upload them through the sidebar at demo time.
3. Go to share.streamlit.io and sign in with GitHub.
4. Click "Create app" -> pick the repo, branch main, main file path app.py.
5. (Advanced settings) choose Python 3.11 -> Deploy and wait for the build.
6. Share the app URL.
