# Anomaly Detection Dashboard

[![Lint](https://github.com/AbhiramCommits/anomaly-detection-dashboard/actions/workflows/lint.yml/badge.svg)](https://github.com/AbhiramCommits/anomaly-detection-dashboard/actions/workflows/lint.yml)

A machine learning pipeline for process sensor anomaly detection, combining Isolation Forest and LSTM Autoencoder models with a Streamlit dashboard for interactive monitoring.

## Overview

This project simulates a **Digital Twin** of an industrial process environment. Four sensor streams — temperature, pressure, flow rate, and vibration — are continuously monitored. Anomalies are injected into 3% of the data and detected using two complementary approaches:

- **Isolation Forest** — tree-based unsupervised method that isolates outliers via random partitioning
- **LSTM Autoencoder** — deep learning model that learns normal behavior and flags sequences with high reconstruction error

The flagged data is surfaced in an interactive Streamlit dashboard for operators to inspect. Both models are also scored on SKAB, a public benchmark with real sensor data.

## Architecture

```
                  ┌──────────────────────┐
                  │   generate_data.py   │
                  │  Synthetic sensors + │
                  │   injected anomalies │
                  └──────────┬───────────┘
                             │
                  ┌──────────▼───────────┐
                  │  process_stream.csv  │
                  │   (50,000 rows × 5)  │
                  └──────────┬───────────┘
                             │
              ┌──────────────┼──────────────┐
              │                             │
   ┌──────────▼──────────┐    ┌─────────────▼────────────┐
   │  isolation_forest   │    │   lstm_autoencoder.py    │
   │  sklearn / IF       │    │   TensorFlow / Keras     │
   │  contamination=0.03 │    │   LSTM(64)→LSTM(32)→     │
   │                     │    │   RepeatVector→          │
   │  anomaly_score      │    │   LSTM(32)→LSTM(64)→Dense│
   │  anomaly_flag       │    │                          │
   └──────────┬──────────┘    └─────────────┬────────────┘
              │                             │
              └──────────────┬──────────────┘
                             │
                  ┌──────────▼───────────┐
                  │  flagged_stream.csv  │
                  │  + anomaly_score     │
                  │  + anomaly_flag      │
                  └──────────┬───────────┘
                             │
                  ┌──────────▼───────────┐
                  │   app/dashboard.py   │
                  │   Streamlit UI       │
                  │                      │
                  │  · Sensor line chart │
                  │  · Anomaly overlay   │
                  │  · Metrics row       │
                  │  · Anomaly table     │
                  └──────────────────────┘
```

## Results on real data (SKAB)

[SKAB](https://github.com/waico/SKAB) has 34 experiments on a water-pump rig with eight sensors and labelled faults, such as closed valves.
Each experiment is handled on its own: the models learn from the first 400 seconds and are scored on the rest.

| Model | Precision | Recall | F1 | False alarm rate |
|---|---:|---:|---:|---:|
| Isolation Forest | **0.737** | 0.586 | 0.653 | **24.2%** |
| LSTM Autoencoder | 0.674 | **0.872** | **0.760** | 48.8% |
| Flag every second as a fault | 0.537 | 1.000 | 0.698 | 100% |

- **F1 needs its reference line here.** More than half of the scored seconds are faults, so flagging everything already gives 0.70. The
  Isolation Forest is below that, and the LSTM Autoencoder only a little above.
- **Neither model could run unattended.** They raise alarms in a quarter to a half of the normal seconds, because the rig drifts away from
  the 400 seconds they learned from.
- The [SKAB leaderboard](https://github.com/waico/SKAB#leaderboard) lists F1 0.74 with 30% false alarms for its own LSTM autoencoder, and
  0.78 for the best models.
- Thresholds come from the training part, not from the labels. In one experiment (`other/2`) that part already contains faults.

Table: [`results/skab_metrics.csv`](results/skab_metrics.csv).

## Results on synthetic data

| Model              | Precision | Recall | F1 Score |
|--------------------|-----------|--------|----------|
| Isolation Forest   | 1.0000    | 1.0000 | 1.0000   |
| LSTM Autoencoder   | 0.7593    | 0.7593 | 0.7593   |

These scores only show that the pipeline works. The injected faults multiply every sensor by 2.5 to 4, which is trivial to separate, and
both models are told that 3% of the rows are faults. Table: [`results/detection_metrics.csv`](results/detection_metrics.csv).

## Folder Structure

```
anomaly-detection-dashboard/
├── app/
│   └── dashboard.py                # Streamlit monitoring dashboard
├── src/
│   ├── generate_data.py            # Synthetic sensor data generator
│   ├── isolation_forest.py         # Isolation Forest training + evaluation
│   ├── lstm_autoencoder.py         # LSTM Autoencoder training + evaluation
│   └── skab_benchmark.py           # Both models on real data (SKAB)
├── data/
│   ├── process_stream.csv          # Raw sensor readings (50,000 rows)
│   └── flagged_stream.csv          # Anomaly-flagged dataset
├── models/
│   ├── isolation_forest.pkl        # Trained IF model
│   └── lstm_autoencoder.h5         # Trained LSTM autoencoder
├── results/
│   ├── detection_metrics.csv       # Results on synthetic data
│   └── skab_metrics.csv            # Results on SKAB
├── deploy/
│   ├── setup.sh                    # Ubuntu EC2 setup script
│   └── README.md                   # AWS deployment guide
├── .github/workflows/
│   └── lint.yml                    # flake8 CI on push to main
└── requirements.txt                # Python dependencies
```

## Local Setup

```bash
# 1. Clone the repo
git clone https://github.com/AbhiramCommits/anomaly-detection-dashboard.git
cd anomaly-detection-dashboard

# 2. (Optional) Create a virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate synthetic data
python src/generate_data.py

# 5. Train models
python src/isolation_forest.py
python src/lstm_autoencoder.py

# 6. Score both models on SKAB (downloads 5 MB, takes a few minutes)
python src/skab_benchmark.py

# 7. Launch dashboard
streamlit run app/dashboard.py
```

Open `http://localhost:8501` in your browser.

## EC2 Deployment

See [`deploy/README.md`](deploy/README.md) for detailed instructions on launching an Ubuntu EC2 instance, configuring the security group, and running the one-command setup script:

```bash
./deploy/setup.sh
```

The dashboard will be available at `http://<public-ip>:8501`.

## Digital Twin Monitoring

This project models a **Digital Twin** — a virtual representation of a physical industrial process — for equipment health monitoring:

- **Sensor Simulation:** Four sensor types (temperature, pressure, flow rate, vibration) are generated from Gaussian distributions mimicking normal operating ranges of a pump, compressor, or rotating machine.
- **Fault Injection:** 3% of data points are randomly amplified by a factor of 2.5–4×, simulating real-world failure modes such as bearing wear, seal leakage, cavitation, or overpressure events.
- **Two models:** The Isolation Forest looks for extreme single readings, the LSTM Autoencoder for sequences that differ from what it learned.
- **Operator Dashboard:** The Streamlit UI mirrors a plant operator's HMI/SCADA screen, with time-window filtering, visual anomaly overlays, live metrics, and a drill-down table of flagged events.

In a production setting, the CSV source would be replaced with a live stream from MQTT, OPC-UA, or AWS Kinesis, and the models would run inference continuously on incoming windows of sensor data.

## What I learned

- **A perfect synthetic score told me nothing.** The Isolation Forest went from F1 1.00 on my own data to 0.65 on real sensors, below the
  score for flagging everything.
- **Report the trivial baseline.** Without the last row of the SKAB table, 0.76 looks better than it is.
