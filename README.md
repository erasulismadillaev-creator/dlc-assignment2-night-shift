# DLC Assignment 2: Operation Night Shift

Character-level CNN for phishing URLs and an LSTM for HDFS log anomalies.
**Team:** Ismadillaev Yerasyl (241268), Nurislam Kuramys (240406), group CS-2403.
Labels everywhere: **1 = phishing / anomaly, 0 = legitimate / normal**. Seed 42.

## Score new data

```bash
pip install -r requirements.txt
python predict.py input.csv output.csv
```

`input.csv` needs a column `url`, or a column `events` such as `E5 E22 E5 E11 E9`. The output has the
same rows plus `score` (0 to 1) and `alert` (0 or 1). Datasets are not needed for this step.
URLs are only read as text; nothing is opened or resolved.

## Where to put the datasets (not included)

| File | Source | Put it in |
|---|---|---|
| `PhiUSIIL_Phishing_URL_Dataset.csv` | https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset | `data/phiusiil/` |
| `Event_traces.csv`, `anomaly_label.csv`, `HDFS.log_templates.csv` (folder `preprocessed` of `HDFS_v1.zip`) | https://zenodo.org/records/8196385 | `data/hdfs/` |

Also create an empty folder `data/processed/`.

## Run order

```bash
cd notebooks
for nb in 01_urls_baseline 02_char_cnn 04_hdfs_rnn 03_redteam 05_handover; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 $nb.ipynb
done
```

03 needs the model from 02; 05 needs the results of 02, 03 and 04. On an Apple M1 (8 GB RAM, CPU only)
the CNN takes about 6 minutes and the LSTM about 3 minutes; the other notebooks take under a minute each.

| Notebook | Task |
|---|---|
| `01_urls_baseline` | class comparison, split by domain, TF-IDF baseline, format check |
| `02_char_cnn` | character CNN, learning curves, threshold, test table |
| `03_redteam` | 10 red-team URLs, the same edits on the validation split |
| `04_hdfs_rnn` | sample, seen/unseen sequences, count baseline, LSTM, order test, three examples |
| `05_handover` | `predict.py` on both files, forecast, CISO brief |

`models/` holds both checkpoints (`.pt`, with vocabulary, L and threshold) and both baselines (`.joblib`, with threshold).
