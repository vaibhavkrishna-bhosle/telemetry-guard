# telemetry-guard dashboard

A Next.js mission-control dashboard for the satellite telemetry fault and
cyber-attack detector.

```
src/                  the dashboard (Next.js, TypeScript, Tailwind)
api/                  the backend: the existing detection service plus /sim routes
old/telemetry-guard/  the detection code, trained models and previous Streamlit app
```

The Python environment (`old/telemetry-guard/venv`) is not in the repository.
`start.ps1` creates it on the first run.

The backend imports the detector from `old/telemetry-guard` and does not change
it, so that folder has to stay where it is.

The dashboard serves the model in `api/model` (version `45c2de614d22`, the one
the project report measured). Retraining in `old/telemetry-guard` does not change
it; set `TG_ARTIFACTS_DIR` to serve another model folder. The model was saved
with scikit-learn 1.9.1, so another version prints a warning when loading it.

## Run it

Right-click `start.ps1` and choose **Run with PowerShell**, or from this folder:

```powershell
.\start.ps1
```

It checks the setup, installs anything missing, starts both servers in one
window and opens the browser. Ctrl+C or closing the window stops them.

To start them by hand instead, use two terminals, both in this folder.

```powershell
npm run api
```

```powershell
npm run dev
```

Then open http://localhost:3000.

The dashboard forwards `/api/*` to `http://127.0.0.1:8000`. Set `API_URL`
before starting Next.js to point it somewhere else.

## Check it

```powershell
npm run test:api
```

```powershell
npm run lint
```

```powershell
npm run build
```

## Screens

| Path | What it does |
|------|--------------|
| `/` | Send a telemetry window, see the verdict, the globe status and the evidence |
| `/timelapse` | Play a scripted satellite pass window by window |
| `/stream` | Score a continuous stream and inject faults or attacks into it |
| `/playground` | Tune one anomaly with sliders and watch the detectors react |
| `/guide` | How a window is judged |

The Earth, the orbits and the banner are illustrations. Every number and status
comes from the detector running on simulated telemetry.

If `TG_API_KEY` is set for the API, the dashboard will be refused: it does not
send a key.
