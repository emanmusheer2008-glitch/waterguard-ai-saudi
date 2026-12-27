# WaterGuard AI Saudi

![WaterGuard](docs/screenshots/banner.jpg)

**[Live demo](https://emanmusheer2008-glitch.github.io/waterguard-ai-saudi/)** · **[API docs](https://waterguard-ai-saudi-production.up.railway.app/docs)** · **[Full report](PROJECT_REPORT.md)**

A hidden leak can run for months before anyone notices. WaterGuard reads a water network's sensors every five minutes, raises an alert when the pattern looks like a serious leak, explains the alert, and shows which sensors to check first.

The idea came from Saudi Arabia, where the ministry's [National Water Strategy](https://www.mewa.gov.sa/en/Ministry/Agencies/TheWaterAgency/Topics/Pages/Strategy.aspx) puts network losses at more than 25% in different regions. The data is not Saudi: the model is trained and tested on BattLeDIM L-Town, an international benchmark built on a simulated network.

## Results

Tested once on 13 September to 31 December 2018, a period the model had never seen.

![Model risk over the test period, with the two severe leak periods in red](docs/screenshots/risk-timeline.png)

Compared with simpler methods on the same period:

| Method | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| **WaterGuard (Random Forest)** | **0.942** | 0.382 | **0.543** | **0.950** |
| Isolation Forest | 0.457 | 0.286 | 0.352 | 0.741 |
| Always raise an alert | 0.285 | 1.000 | 0.444 | 0.500 |
| Logistic Regression | 0.214 | 0.007 | 0.013 | 0.220 |

Of 3,643 alerts, 3,433 were right. The model alerted at the very first step of both leaks in the test period, but then went quiet too often: it missed 5,561 of the 8,994 severe five-minute steps. Low recall is its biggest weakness.

The first version caught almost nothing (recall 0.002). It used the month as a feature and the default 0.5 threshold. Version 2 dropped the month, used 60 features instead of 20 and picked its threshold on separate validation data.

## How it works

`119 sensor signals → checks → 60 features → Random Forest → risk score → alert and explanation`

- **No peeking at the future.** Train on January to August, choose the threshold (0.22) on August to September, test on the rest. Automated tests check that the leak labels never reach the model.
- **Every alert is explained.** Each signal is set back to its normal value, one at a time, to see how much the risk drops.
- **Where to look first.** The 33 pressure sensors are ranked by how far they have fallen below normal. In the two test leaks, the sensor nearest the leaking pipe ranked 1st and 2nd. This is a starting point, not an exact location.

![An alert, the signals behind it and the sensors to inspect first](docs/screenshots/alert-detail.png)

## Try it with a file

Open the [live demo](https://emanmusheer2008-glitch.github.io/waterguard-ai-saudi/) and choose **Analyze data**, or send the file to the API. It checks the file, scores every five-minute step and returns the alerts, the reasons and the sensors to inspect.

The file needs one row every five minutes, a `Timestamp` column and the 119 L-Town columns:

| Sensors | Columns | Unit |
|---|---:|---|
| Pressure | 33 | m |
| Demand | 82 | L/h |
| Flow | 3 | m³/h |
| Tank level | 1 | m |

A blank template and a ready example are in [`samples/`](samples/README.md). Uploaded files are processed in memory and not stored.

## Limits

- The test period has only two severe leaks, so the results may not hold for others.
- It only works on L-Town data. Any other network needs its own labelled history and a new model.
- "Severe" means total leakage of 40 m³/h or more. That is a threshold chosen for this project, not an official standard.
- It has not been tested on a real network and must not be used for real operating decisions.

## What I would improve next

1. Keep an alert open through a whole leak instead of judging each five minutes alone. This should help recall.
2. Test on several periods of the year, not just one.
3. Find a definition of "severe" that works across years. In the 2019 data, 82% of the steps would already count as severe.

## Run it

Needs Python 3.12 or newer.

```bash
git clone https://github.com/emanmusheer2008-glitch/waterguard-ai-saudi.git
cd waterguard-ai-saudi
pip install -r requirements.txt
python -m streamlit run app.py              # dashboard
python -m uvicorn api.main:app --port 8000  # API
```

**Data setup:** the trained model is included. To retrain it, run `python scripts/download_data.py`, then `python src/train_v2.py`.

**Tests:** `pip install -r requirements-dev.txt`, then `python -m pytest -q`. All 95 pass with the raw data; without it, 89 pass and 6 are skipped.

## Where things are

| | |
|---|---|
| [`src/waterguard/`](src/waterguard/) | features, model service, explanations |
| [`api/`](api/) | FastAPI service, described in [`docs/API.md`](docs/API.md) |
| [`samples/`](samples/README.md) | example file and blank template for uploads |
| [`DEVELOPMENT_LOG.md`](DEVELOPMENT_LOG.md) | what went wrong and how it was fixed |

**Built with:** Python, pandas, scikit-learn, Streamlit, Plotly, FastAPI and pytest. The API runs on Railway and the website on GitHub Pages.

## Data credit

Vrachimis et al. (2020), *Dataset of BattLeDIM: Battle of the Leakage Detection and Isolation Methods*, [doi:10.5281/zenodo.4017659](https://doi.org/10.5281/zenodo.4017659), CC BY 4.0. The sample file is an excerpt with shifted dates. No licence has been chosen yet for this project's own code.

Independent student project by **Eman Musheer**, not affiliated with any Saudi government body or water utility. Built with AI assistance.
