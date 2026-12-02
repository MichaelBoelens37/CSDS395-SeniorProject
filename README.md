Starter repo: **NativeScript-Vue 3 + TypeScript** mobile app and **Python FastAPI** backend.

```
.
├── backend/                  FastAPI app
│   ├── app/
│   │   ├── main.py           app setup, router registration
│   │   ├── config.py         settings from env / .env
│   │   ├── schemas.py        request/response models
│   │   ├── detection.py      YOLO person detector (loaded once, swappable in tests)
│   │   ├── detection_log.py  appends every detection to data/detections.csv
│   │   └── routers/
│   │       ├── example.py    /api/health and /api/echo (copy this to add endpoints)
│   │       └── detect.py     /api/detect: photo in, person boxes out
│   ├── scripts/
│   │   └── detect_image.py   send a photo file to /api/detect without the app
│   └── tests/                pytest tests
├── frontend/                 NativeScript-Vue app
│   ├── app/
│   │   ├── app.ts            entry point
│   │   ├── app.css           shared styles (Tailwind utilities also available)
│   │   ├── api/              typed API client + types (mirror of schemas.py)
│   │   ├── components/       reusable pieces
│   │   ├── vision/           iOS live camera + box-overlay math for the Vision screen
│   │   └── views/            one file per screen
│   ├── App_Resources/        Android/iOS native config (icons, manifest, Info.plist)
│   ├── nativescript.config.ts
│   └── webpack.config.js     build config (+ --env.apiUrl support)
├── web/                      the same app as a website (Vue + Vite), hosted on GitHub Pages
├── model/                    Ishika's pattern pipeline, used by /api/analyze
├── Dockerfile                the backend as a container, for hosting it online
├── docs/decisions/           short records of important technical decisions
└── .github/workflows/        ci.yml (tests on every PR), deploy-web.yml (website → GitHub Pages)
```

## Quick start: run the app on your phone
This is the easiest way to try the app. It needs **no Xcode or Android Studio**: the NativeScript Preview app on your phone runs our code, and your laptop runs the backend. Works on macOS and Windows.

### 1. Install once
On your **laptop**:
- [Git](https://git-scm.com/downloads)
- [Python 3.12](https://www.python.org/downloads/) (3.11+ works). On Windows, tick **"Add python.exe to PATH"** in the installer.
- [Node.js 22 LTS](https://nodejs.org/) (20+ works)

On your **phone**:
- The **NativeScript Preview** app from the App Store or Google Play.

### 2. Get the code
```bash
git clone https://github.com/MichaelBoelens37/CSDS395-SeniorProject.git
cd CSDS395-SeniorProject
```

### 3. Set up the backend (once)
macOS:
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -r requirements-vision.txt   # YOLO + PyTorch: a large download, takes a few minutes
```
Windows (PowerShell):
```powershell
cd backend
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -r requirements-vision.txt
```
If PowerShell refuses to run `activate`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

### 4. Set up the app (once)
```bash
cd frontend
npm install
```

### 5. Run it (every time)
Your laptop and phone must be on the **same Wi-Fi**. Use two terminals.

**Terminal 1, backend** (from `backend/`, with the virtual environment activated as in step 3):
```bash
uvicorn app.main:app --reload --host 0.0.0.0
```
If your computer asks whether Python may accept incoming network connections, click **Allow** (on Windows, allow it on **Private networks**).

**Find your laptop's IP address:**
- macOS: `ipconfig getifaddr en0`
- Windows: run `ipconfig` and copy the **IPv4 Address** under your Wi-Fi adapter

**Check the phone can reach the laptop:** in the phone's browser, open `http://<your-ip>:8000/api/health`. You should see `{"status":"ok",...}`. If it doesn't load, see [Troubleshooting](#troubleshooting) before going further.

**Terminal 2, app** (from `frontend/`):
```bash
npx ns preview --env.apiUrl=http://<your-ip>:8000
```
Scan the QR code it prints with the Preview app. Code changes on the laptop reload on the phone automatically.

### 6. Use it
Go to the **Scan** tab.
- **Upload → Upload image:** pick a photo. YOLO draws a box around each person with its confidence, e.g. `PERSON 87%`.
- **Upload → Test patterns** (after uploading): runs Ishika's pattern pipeline on the photo. You get YOLO's confidence, which body parts it relies on (with a heatmap), and the photo with each pattern in `model/best_patterns/` printed on the clothing, with how much each lowers the confidence. Takes a few seconds; the first run also loads the models (and downloads `yolov8n.pt` / `yolov8n-pose.pt` into `model/` the very first time).
- **Live camera:** allow camera access when asked. Boxes update about every ¾ second; **Ⅱ** pauses, **●** analyzes one frame now.

Every detection is also appended to `backend/data/detections.csv`, and detections and pattern analyses are saved to the shared database (see `backend/README.md`).

**Pattern analysis tables:** pattern results go in the `region_results` and `pattern_results` tables. They're created by a migration that has to be applied **once** to the shared database (coordinate with the team first): from `backend/`, `python -m alembic upgrade head`. Until then, Test patterns still works but its results aren't saved (the app says "not saved to the database").

To change which patterns are tested, add or remove PNG/JPEG files in `model/best_patterns/` and restart the backend.

| Feature | iPhone (Preview app) | Android phone (Preview app) |
|---|---|---|
| Upload image | ✅ | should work (not yet tested) |
| Live camera | ✅ | ❌ needs a full Android build (see [Full builds](#full-builds-xcode--android-studio)) |

### Troubleshooting
- **The health check doesn't load on the phone / the app says "Could not reach the backend at …":** campus Wi-Fi often blocks phones from talking to laptops. Turn on your phone's **hotspot**, connect the laptop to it, find the laptop's new IP, and restart Terminal 2 with that IP. Also check the backend terminal is still running and that you used the right IP (it changes when you switch networks).
- **The first detection takes several seconds:** the YOLO model loads on first use (and downloads `yolo11n.pt` the very first time, so you need internet). Later detections are fast.
- **"Ultralytics is not installed":** run `pip install -r requirements-vision.txt` with the virtual environment activated.
- **The camera permission was denied:** iOS only asks once. Tap **Open Settings** in the app, or go to Settings → NativeScript Preview → Camera.
- **Something acts strangely after pulling new code:** run `npm install` in `frontend/` and `pip install -r requirements-dev.txt` in `backend/`, then restart both terminals.

## Website (no Preview app needed)
`web/` is the same app (Scan with Upload, Live camera and Test patterns; Home) as a website. It works in any phone or laptop browser and shares the API client and types with the phone app (`frontend/app/api/`), so a backend change only needs updating there once.

### Run it locally
With the backend running (Terminal 1 above), in a second terminal:
```bash
cd web
npm install        # once
npm run dev
```
Open http://localhost:5173. The dev server forwards `/api` to the backend on `localhost:8000`, so no other setup is needed. A phone on the same Wi-Fi can open `http://<your-ip>:5173` too; Upload works there, but browsers only allow the **live camera** on `https://` or `localhost`.

### How it's hosted
- **Website:** `.github/workflows/deploy-web.yml` builds `web/` and publishes it to GitHub Pages on every push to `main` that changes it. One-time setup in the repo's **Settings**: Pages → Source: **GitHub Actions**; Secrets and variables → Actions → **Variables** → `VITE_API_URL` = the hosted backend's `https://` address.
- **Backend:** the `Dockerfile` at the repo root packages the backend, Ishika's pipeline and the YOLO weights (CPU-only PyTorch). `.github/workflows/deploy-backend.yml` builds it on GitHub and deploys it to **Azure Container Apps** (Azure for Students) on every push to `main` that changes the backend or the pipeline. The container gets `DB_HOST`, `DB_USER`, `DB_PASSWORD` (same as `backend/.env`) and `CORS_ORIGINS=https://michaelboelens37.github.io` so the website may call it. It needs about 1 GB of memory and must be able to reach Supabase on port 5432. It sleeps when unused, so the first request after a while takes up to a minute.

### Hosting the backend on Azure
Already set up on Michael's Azure for Students subscription (region North Central US, the only US region students may use):

| | Name |
|---|---|
| Resource group | `capstone` |
| Container registry | `csds395capstone` (`csds395capstone.azurecr.io`) |
| Container Apps environment | `capstone-env` |
| Container app | `capstone-backend`: 1 CPU, 2 GB, 0–1 copies |
| Backend URL | https://capstone-backend.whitesea-11f9afca.northcentralus.azurecontainerapps.io |

Azure for Students can't build images in Azure, so GitHub Actions builds the image and pushes it to the registry. GitHub repo settings it needs (Settings → Secrets and variables → Actions):
- **Variables:** `AZURE_RESOURCE_GROUP=capstone`, `AZURE_CONTAINERAPP=capstone-backend`, `AZURE_ACR_NAME=csds395capstone`, `AZURE_CLIENT_ID=8586724b-d0a5-41eb-906b-f82de31c99b0`, `AZURE_TENANT_ID=dc1c97ee-7a12-4624-9a01-9ad4f05d1311`, `AZURE_SUBSCRIPTION_ID=fd6bf6f6-1da5-456b-a163-7dc9a8b73ce3`, and for the website `VITE_API_URL=` the backend URL above.
- **No secrets.** GitHub signs in as the managed identity `capstone-github-deploy` (Contributor on the `capstone` resource group), which trusts GitHub's short-lived sign-in token for this repo's `main` branch only (federated credential `github-main`). CWRU's directory doesn't let students create app registrations, which is why it isn't a service principal with a password.

The database password is stored in the container app as the secret `db-password`. To set or change it from your `backend/.env`: `bash backend/scripts/set_azure_db_password.sh`.

**Costs** (from the $100 student credit; no card): the registry is about $5/month. The app sleeps when unused, so it normally stays within Azure's monthly free allowance; the first request after it sleeps takes up to a minute. For a demo, keep it awake with `az containerapp update -g capstone -n capstone-backend --min-replicas 1` (costs credit while on; set it back to `0` afterwards).

### Checks
```bash
cd web && npm test && npm run build
```

## Full builds (Xcode / Android Studio)
Needed to install the app as its own app, to use the Live camera on Android, or to test anything the Preview app can't load. Most of the time the Quick start above is enough.

### Prerequisites
- Python 3.11+
- Node.js 20+ (22 recommended)
- **NativeScript environment setup** for each platform you'll run: follow https://docs.nativescript.org/setup
  - Android (Windows, macOS, Linux): JDK 17, Android Studio, an emulator or a phone with USB debugging
  - iOS (macOS only): Xcode + CocoaPods
  - Confirm with `cd frontend && npm install && npx ns doctor android` (or `ios`). Fix everything it reports before continuing.

The NativeScript CLI is a dev dependency, so use `npx ns …` inside `frontend/` and everyone gets the same version.

### Run it locally
Use two terminals.

**Backend** (http://localhost:8000, interactive docs at http://localhost:8000/docs)
```bash
cd backend
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --host 0.0.0.0
```
`--host 0.0.0.0` lets emulators and phones on your network reach it.

**App**
```bash
cd frontend
npm install
npm run android                    # or: npm run ios  (macOS only)
```
The first build is slow (several minutes); later runs hot-reload on save.

The home screen shows whether the app can reach the backend and has a small form that round-trips a message through `POST /api/echo`.

#### Which backend address the app uses
| Running on | Address used | What to do |
|---|---|---|
| Android emulator | `http://10.0.2.2:8000` | nothing (10.0.2.2 is the emulator's name for your computer) |
| iOS simulator | `http://localhost:8000` | nothing |
| Physical phone | your computer's LAN IP | `npx ns run android --env.apiUrl=http://<your-ip>:8000` (phone and computer on the same Wi-Fi) |

Campus Wi-Fi often blocks device-to-device traffic. If a physical phone can't connect, use an emulator or a phone hotspot.

## Person detection (phone camera → backend → CSV)
On the **Vision** tab, tap **●** to take a photo. The app uploads it to `POST /api/detect`, the backend runs YOLO (people only), draws the returned boxes over the photo, and appends the result to `backend/data/detections.csv`.

**One-time setup** on the computer running the backend (large download, includes PyTorch):
```bash
cd backend
pip install -r requirements-vision.txt
```
The first detection loads the model, which takes a few seconds. By default `yolo11n.pt` is downloaded on first use. To use the copy in `personDetect/` instead, put `YOLO_MODEL_PATH=../personDetect/yolo11n.pt` in `backend/.env`.

**Test the backend without the phone:**
```bash
python scripts/detect_image.py path/to/photo.jpg --condition "black hoodie"
```

**The CSV** (`backend/data/detections.csv`, appended to, never overwritten):
- One row per detected person; one row with empty box columns when nobody is found, so every photo is counted.
- `frame_id` groups the rows from one photo; `session_id` groups the photos from one app launch.
- `condition` is whatever is typed in the app's *Test condition* box when the photo is taken.
- `inference_ms` is model time on the server only (no network time).
- Close the file in Excel while collecting data. Excel locks it on Windows; the app then shows "not saved to CSV".

**Using the Android emulator's camera:** in Android Studio → Device Manager → edit the device → *Advanced Settings* → set *Back camera* to *Webcam0* to use your laptop's webcam.

Settings (env vars or `backend/.env`): `YOLO_MODEL_PATH`, `DETECTION_CONFIDENCE` (default 0.25), `DETECTIONS_CSV_PATH`, `MAX_IMAGE_BYTES`.

## Tests and checks
```bash
cd backend && pytest
cd frontend && npm run typecheck && npm test && npm run bundle:check
```
- `tests/test_detect.py` uses a fake detector, so it runs everywhere. `tests/test_detect_yolo.py` runs the real model and is skipped unless `requirements-vision.txt` is installed (CI skips it).
- `npm test` runs Vitest on plain-TypeScript code (the API client and `app/vision/overlay.ts`). Keep logic that you want unit-tested out of `.vue` files and free of `@nativescript/core` imports.
- `npm run bundle:check` compiles the app without the Android/iOS SDKs. It catches template/import errors but is not a substitute for running the app.
- UI behavior is checked by running on an emulator or device.

CI runs all of these on every pull request.

## Adding a feature (end to end)
1. **Backend model:** add request/response classes to `backend/app/schemas.py`.
2. **Backend route:** add an endpoint to a router in `backend/app/routers/` (or copy `example.py` and register it in `main.py`).
3. **Backend test:** add a test in `backend/tests/`.
4. **Frontend type:** mirror the model in `frontend/app/api/types.ts`.
5. **Frontend call:** add a function to `createApi` in `frontend/app/api/client.ts`, plus a test in `client.spec.ts`.
6. **UI:** use it from a component; for a new screen, add `frontend/app/views/YourScreen.vue` (root element `<Page>`) and open it with `$navigateTo(YourScreen)` (see `Home.vue`).

## Team workflow
- `main` is always runnable. Don't push to it directly.
- Branch per task: `feature/<short-name>` or `fix/<short-name>`.
- Open a pull request, link the GitHub Issue, get one teammate's review, make sure CI is green, then merge.
- Record significant technical choices in `docs/decisions/` (copy `0001-frontend-framework.md`). These feed straight into the progress and final reports.
- Never commit `.env` files, datasets, model weights, or `frontend/platforms/`; `.gitignore` already excludes them.
- If a build acts strangely after pulling, run `npm run clean` in `frontend/`, then build again.

## Security note
Dev builds allow plain HTTP to local addresses (`App_Resources/Android/src/main/res/xml/network_security.xml` and `NSAllowsLocalNetworking` in `App_Resources/iOS/Info.plist`). Switch to HTTPS and tighten these before any real release.
