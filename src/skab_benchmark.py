"""Score both detectors on SKAB, a public benchmark with labelled faults in a real water-pump rig.

    python src/skab_benchmark.py

Downloads SKAB on the first run (5 MB, GPL-3.0, not committed). Each of the 34
experiments is handled on its own, as the benchmark prescribes: a detector learns from the first
400 seconds, normal operation in all but one of them, and is scored on the rest. Settings are
the ones used on the synthetic stream. Thresholds come from the training part
only, never from the labels.
"""

import io
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

URL = "https://codeload.github.com/waico/SKAB/tar.gz/refs/heads/master"
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "skab"
TRAIN_ROWS = 400
SEQ_LEN = 30
SEED = 42


def load():
    if not DATA.exists():
        with urllib.request.urlopen(URL, timeout=120) as response:
            archive = tarfile.open(fileobj=io.BytesIO(response.read()))
        for member in archive.getmembers():
            path = Path(member.name)
            if member.isfile() and path.suffix == ".csv" and path.parent.name in ("valve1", "valve2", "other"):
                target = DATA / path.parent.name / path.name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.extractfile(member).read())
    for path in sorted(DATA.glob("*/*.csv")):
        frame = pd.read_csv(path, sep=";")
        x = frame.drop(columns=["datetime", "anomaly", "changepoint"]).to_numpy(float)
        yield f"{path.parent.name}/{path.stem}", x, frame["anomaly"].to_numpy(int)


def isolation_forest(train, test):
    model = IsolationForest(contamination=0.03, random_state=SEED).fit(train)
    return (model.predict(test) == -1).astype(int)


def windows(x):
    return np.stack([x[i : i + SEQ_LEN] for i in range(len(x) - SEQ_LEN + 1)]).astype("float32")


def row_errors(model, x):
    """Mean reconstruction error of each row over every window that contains it."""
    batch = windows(x)
    errors = np.square(model.predict(batch, batch_size=512, verbose=0) - batch).mean(axis=2)
    total, count = np.zeros(len(x)), np.zeros(len(x))
    for start, window in enumerate(errors):
        total[start : start + SEQ_LEN] += window
        count[start : start + SEQ_LEN] += 1
    return total / count


def lstm_autoencoder(train, test):
    from tensorflow import keras

    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)
    layers = keras.layers
    model = keras.Sequential(
        [
            layers.Input((SEQ_LEN, train.shape[1])),
            layers.LSTM(64, return_sequences=True),
            layers.LSTM(32),
            layers.RepeatVector(SEQ_LEN),
            layers.LSTM(32, return_sequences=True),
            layers.LSTM(64, return_sequences=True),
            layers.TimeDistributed(layers.Dense(train.shape[1])),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    batch = windows(train)
    model.fit(batch, batch, epochs=20, batch_size=32, verbose=0)
    return (row_errors(model, test) > np.percentile(row_errors(model, train), 97)).astype(int)


def summary(name, truth, flags):
    tp = int((truth & flags).sum())
    fp, fn = int(flags.sum()) - tp, int(truth.sum()) - tp
    return {
        "model": name,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "false_alarm_rate": fp / int((truth == 0).sum()),
    }


def main():
    truths, flags = [], {"Isolation Forest": [], "LSTM Autoencoder": []}
    for name, x, y in load():
        scaler = StandardScaler().fit(x[:TRAIN_ROWS])
        train, test = scaler.transform(x[:TRAIN_ROWS]), scaler.transform(x[TRAIN_ROWS:])
        truths.append(y[TRAIN_ROWS:])
        flags["Isolation Forest"].append(isolation_forest(train, test))
        flags["LSTM Autoencoder"].append(lstm_autoencoder(train, test))
        print(name, len(test), int(y[:TRAIN_ROWS].sum()), "anomalies in training part", flush=True)
    truth = np.concatenate(truths)
    rows = [summary(model, truth, np.concatenate(parts)) for model, parts in flags.items()]
    rows.append(summary("Flag everything", truth, np.ones_like(truth)))
    table = pd.DataFrame(rows).round(4)
    table.to_csv(ROOT / "results" / "skab_metrics.csv", index=False)
    print(f"{len(truths)} experiments, {len(truth)} scored seconds, {truth.mean():.1%} anomalous")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
