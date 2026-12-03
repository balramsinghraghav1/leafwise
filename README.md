# Leafwise: Image-Based Plant Disease Detection (Group G176)

Website: landing page, register / login, leaf detection (DINOv2 + LoRA trained on PlantVillage), per-user scan history in MongoDB Atlas, disease guide and printable reports.

## 1. Set up (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt   # includes transformers, needed for the DINOv2 model
```

## 2. Put your trained model (and result files) here
From the Colab results folder (`/content/results/dinov2-base_lora_full/`) copy into the project's `model/` folder:

| File from Colab | Save it as | Why |
|---|---|---|
| `plant_model_dinov2-base.pt` | `model/plant_model.pt` | the model the website uses (**keep this exact name**) |
| `metrics.json` | `model/metrics.json` | numbers shown on the landing page |
| `plantdoc_comparison.csv` | `model/plantdoc_comparison.csv` | GoogLeNet vs DINOv2 table on the landing page |

Keep your old GoogLeNet file as `model/plant_model_googlenet.pt`. The website still understands the old GoogLeNet file too, so you can switch back by renaming it to `plant_model.pt`.
If `metrics.json` / `plantdoc_comparison.csv` are missing, the site simply hides those numbers.
Restart the app after changing any file in `model/`.

## 3. Fill in `.env`
Copy `.env.example` to `.env` (if you already have a `.env` with your real values, just keep it).

| Variable | What to paste |
|---|---|
| `MONGODB_URI` | Atlas > Database > Connect > Drivers > connection string (replace `<db_username>` and `<db_password>`) |
| `MONGODB_DB_NAME` | database name, e.g. `leafwise` |
| `FLASK_SECRET_KEY` | a long random string: `python -c "import secrets;print(secrets.token_hex(32))"` (keeps users logged in between restarts) |
| `MODEL_PATH` | leave as `model/plant_model.pt` |

In Atlas, also check **Network Access** allows your IP address.
Collections `users` and `predictions` are created automatically.

## 4. Run
```powershell
python app.py
```
Open http://127.0.0.1:5000. To try it on a phone on the same Wi-Fi, open `http://<your-PC-IP>:5000`.

## Pages
| URL | What |
|---|---|
| `/` | Landing page: project, dataset link, the 14 crops and 26 diseases it detects |
| `/register`, `/login` | Accounts (passwords are hashed, CSRF protected, login attempts rate limited) |
| `/detect` | Upload or take a photo, optional crop selection, top-5 result with advice |
| `/history` | Your past scans, stats, filter, delete |
| `/scan/<id>` | Full printable report of one scan |
| `/guide` | Searchable disease guide (public) |

## Troubleshooting
- **"Model file not found"**: put `plant_model.pt` in `model/` and restart.
- **"database is not reachable"**: check `MONGODB_URI` and Atlas Network Access.
- Everyone logged out after each restart: set a real `FLASK_SECRET_KEY`.
- Retraining: see `train.py` (same format of checkpoint as the Colab notebook).
