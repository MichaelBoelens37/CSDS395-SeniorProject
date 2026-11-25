Starter repo: **NativeScript-Vue 3 + TypeScript** mobile app and **Python FastAPI** backend.

```
.
├── backend/                  FastAPI app
│   ├── app/
│   │   ├── main.py           app setup, router registration
│   │   ├── config.py         settings from env / .env
│   │   ├── schemas.py        request/response models
│   │   ├── detection.py      YOLO person detector (loaded once, swappable in tests)
│   │   ├── detection_log.py  appends every detection to the experiment CSV
│   │   └── routers/
│   │       ├── example.py    /api/health and /api/echo (copy this to add endpoints)
│   │       └── detect.py     /api/detect: photo in, person boxes out, CSV row written
│   ├── scripts/
│   │   └── detect_image.py   send a photo file to /api/detect without the app
│   └── tests/                pytest tests
├── frontend/                 NativeScript-Vue app
│   ├── app/
│   │   ├── app.ts            entry point
│   │   ├── app.css           shared styles (Tailwind utilities also available)
│   │   ├── api/              typed API client + types (mirror of schemas.py)
│   │   ├── components/       reusable pieces
│   │   ├── vision/           camera capture + box-overlay math for the Vision screen
│   │   └── views/            one file per screen
│   ├── App_Resources/        Android/iOS native config (icons, manifest, Info.plist)
│   ├── nativescript.config.ts
│   └── webpack.config.js     build config (+ --env.apiUrl support)
├── docs/decisions/           short records of important technical decisions
└── .github/workflows/ci.yml  backend tests + frontend typecheck/tests/bundle on every PR
```

## Prerequisites
- Python 3.11+
- Node.js 20+ (22 recommended)
- **NativeScript environment setup** for each platform you'll run: follow https://docs.nativescript.org/setup
  - Android (Windows, macOS, Linux): JDK 17, Android Studio, an emulator or a phone with USB debugging
  - iOS (macOS only): Xcode + CocoaPods
  - Confirm with `cd frontend && npm install && npx ns doctor android` (or `ios`). Fix everything it reports before continuing.

The NativeScript CLI is a dev dependency, so use `npx ns …` inside `frontend/` and everyone gets the same version.

## Run it locally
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

### Which backend address the app uses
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

## Pattern previews
Install the image-processing dependency and run the script from any working directory:
```bash
python -m pip install -r patterncreation/requirements.txt
python patterncreation/castPatterns.py
```
The script composites all ten patterns onto every photo in `patterncreation/baseimages/` and saves labeled PNGs in `patterncreation/outputs/`.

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
