# 🫀 Heart Rhythm Problems from ECG Signals

## 📌 Project Overview

This project trains deep learning models to read raw ECG signals and detect heart rhythm problems such as atrial fibrillation. Instead of stopping at a high test score, it checks how much of that score is real in four stages:

1. **Data audit:** cleans 45,152 12-lead ECGs from two Chinese hospitals and finds that the diagnosis labels depend on which hospital read the ECG.
2. **Models against a simple rule:** compares a 34-layer residual 1D CNN and a small baseline CNN with a heart-rate rule that uses only 4 numbers per ECG.
3. **1 lead vs 12 leads:** retrains on a single lead to see how much a smartwatch-style recording loses.
4. **External tests:** runs the single-lead models, without retraining, on handheld ECGs (PhysioNet 2017) and Holter recordings (MIT-BIH).

The residual network is a PyTorch 2 port of the architecture described by Hannun et al. (2019), adapted from GPL-3.0 code (see `License` below), with a rewritten data pipeline, training loop and evaluation.

> For learning and research only. Not a diagnostic tool.

---

## 📂 Repository Files

| File / Folder | Description |
|---|---|
| `ecg_arrhythmia_detection.ipynb` | The full project in 11 sections: data exploration, labels, cleaning, patient-level split, baseline CNN, residual network, evaluation, 1 lead vs 12 leads, external tests, conclusion |
| `figures/` | All 11 figures produced by the notebook |
| `output/` | Test results, paired comparisons, external results, record metadata, quality checks and heart-rate features |
| `output/models/` | Training history (loss and macro F1 per epoch) for all 8 models |
| `output/splits/ecg12_split.csv` | The train, validation and test split, by record ID |
| `LICENSE` | GPL-3.0 |

Raw data and trained weights are not included. The data is free to download from PhysioNet (see **How to Reproduce**).

---

## 🗂️ Datasets

| Dataset | Role | Leads | Sampling rate | Records |
|---|---|---|---|---|
| A large-scale 12-lead ECG database for arrhythmia study | Training and internal test | 12 | 500 Hz | 45,152 (10 s each) |
| PhysioNet/CinC Challenge 2017 | External test, handheld device | 1 (close to lead I) | 300 Hz | 8,528 (9 to 60 s) |
| MIT-BIH Arrhythmia Database | External test, Holter | 2 (MLII used) | 360 Hz | 48 records, 47 subjects (30 min) |

---

## 🧹 Data Preparation

- **Cleaning:** first 10 seconds kept, 0.5 to 40 Hz band-pass filter, resampled to 200 Hz (the rate used by Hannun et al.), each lead normalized within its own record. All 45,152 records were cleaned in 44 seconds using every CPU core.
- **Exclusions:** 2 unreadable files, 97 records with missing values, 1,500 records with flat leads (969 of them missing all six chest leads, almost all from Ningbo) and duplicate signals. The final cohort is **43,446 records** (Ningbo 33,250, Shaoxing 10,196).
- **Label groups:** Stage A is normal sinus rhythm vs abnormal rhythm. Stage B is normal, AF/flutter, slow (sinus bradycardia) and fast (sinus or supraventricular tachycardia). 41,115 records are usable for Stage B.
- **Split:** random 70/15/15 split stratified by hospital and rhythm (29,476 / 6,316 / 6,317 records), with 0 shared records and 0 shared signals between splits. The test set was used only once, after all models were trained.

---

## 🛠️ Skills and Tools

- **Deep learning:** PyTorch 2 (Apple Silicon GPU), 1D CNNs, residual networks, class-weighted loss, early stopping
- **Signal processing:** wfdb, Butterworth band-pass filtering, polyphase resampling, beat detection
- **Study design:** patient-level split, duplicate detection, hospital label audit, external validation, subject-level bootstrap
- **Evaluation:** macro F1, bootstrap and paired bootstrap confidence intervals, sensitivity, specificity, PPV, AUROC
- **Analysis:** pandas, NumPy, SciPy, scikit-learn, Matplotlib, joblib

---

## 📈 Questions Answered

1. Can the labels be trusted across the two hospitals?
2. Is "one record per patient" true, and is the split leak-free?
3. How much do deep models add over a simple heart-rate rule?
4. Does a 34-layer residual network beat a small CNN?
5. How much accuracy is lost with a single lead, as on a smartwatch?
6. Do the models still work on new devices, and where do their false alarms come from?

---

## 💡 Key Insights

### 1. The hospital decides some of the labels

The two hospitals code atrial fibrillation and atrial flutter very differently.

| | Shaoxing | Ningbo |
|---|---|---|
| Atrial fibrillation | 1,780 | **0** |
| Atrial flutter | 445 | **7,615** |

The Ningbo records are also sorted by diagnosis: flutter fills almost every record in some blocks of record numbers, and sinus rhythm in others. Splitting by record number would leak labels, so the split is random and stratified. Fibrillation and flutter were merged into one **AF/flutter** class, the same grouping used by Hannun et al.

<img src="figures/03_label_rates_by_record_block.png" width="750">

### 2. The same ECG appears at both hospitals, sometimes with different diagnoses

87 groups of identical signals were found, 71 of them spanning both hospitals. In 21 groups the labels disagree, mostly supraventricular tachycardia at Shaoxing vs paroxysmal ventricular tachycardia at Ningbo for the exact same signal. One copy was kept when labels agreed, and the whole group was dropped when they did not.

### 3. A heart-rate rule is a strong reference, but the networks beat it

The classes split at about 60 and 100 bpm, the textbook cutoffs for slow and fast rhythms. Median heart rate: normal 74, AF/flutter 93, slow 56, fast 110 bpm.

<img src="figures/08_heart_rate_vs_irregularity.png" width="650">

| Test set (macro F1, 95% CI) | Stage A (2 classes) | Stage B (4 classes) |
|---|---|---|
| Heart-rate rule (4 numbers from lead II) | 0.950 (0.943 to 0.957) | 0.920 (0.912 to 0.927) |
| Baseline CNN (218,818 parameters) | 0.971 (0.966 to 0.977) | 0.973 (0.969 to 0.978) |
| Residual network (10.5 million parameters) | **0.980 (0.975 to 0.984)** | **0.979 (0.975 to 0.983)** |

Paired bootstrap on the same test records (Stage B):

| Comparison | Difference in macro F1 (95% CI) |
|---|---|
| Residual network minus heart-rate rule | +0.059 (0.052 to 0.066) |
| Residual network minus baseline CNN | +0.006 (0.002 to 0.010) |

The residual network's gain over the baseline is small but consistent.

<img src="figures/06_learning_curves_baseline_vs_resnet.png" width="750">

### 4. The main error is AF/flutter vs fast rhythm

<img src="figures/07_confusion_matrices_stageB.png" width="750">

| Stage B, residual network | Recall | Precision | F1 |
|---|---|---|---|
| Normal | 0.978 | 0.980 | 0.979 |
| AF/flutter | 0.975 | 0.980 | 0.977 |
| Slow | 0.996 | 0.992 | 0.994 |
| Fast | 0.966 | 0.966 | 0.966 |

29 AF/flutter records were predicted as fast and 23 fast records as AF/flutter. The scatter plot shows a cluster of AF/flutter records at 140 to 160 bpm with almost no beat irregularity, which fits atrial flutter with regular conduction.

Performance also differs by hospital: Stage B macro F1 is 0.969 at Shaoxing and 0.983 at Ningbo.

### 5. Lead II alone nearly matches 12 leads; lead I does not

<img src="figures/09_single_lead_vs_12_lead.png" width="600">

| Residual network, Stage B | Macro F1 (95% CI) | AF/flutter recall |
|---|---|---|
| 12 leads | 0.979 (0.975 to 0.983) | 0.975 |
| Lead II only | 0.977 (0.973 to 0.981) | 0.970 |
| Lead I only | 0.969 (0.964 to 0.973) | 0.949 |

A lead-I-style recording, closest to a smartwatch, misses about 1 in 20 AF/flutter cases, compared with about 1 in 40 for 12 leads. P waves, whose absence is a sign of AF, are usually larger in lead II than in lead I.

### 6. On new devices, the models still find AF but raise many more false alarms

<img src="figures/10_external_af_roc.png" width="750">

| AF vs not AF, residual network | Sensitivity | Specificity | PPV | AUROC |
|---|---|---|---|---|
| Internal test, lead I | 0.949 | 0.990 | 0.966 | 0.998 |
| PhysioNet 2017, handheld (8,234 recordings) | 0.958 | 0.797 | 0.323 | 0.941 |
| Internal test, lead II | 0.970 | 0.992 | 0.973 | 0.999 |
| MIT-BIH, Holter (7,150 windows) | 0.997 | 0.936 | 0.652 | 0.998 |

On the handheld recordings, only about 1 in 3 AF alarms is correct. The residual network still generalized better than the baseline (specificity 0.797 vs 0.722 on PhysioNet 2017, 0.936 vs 0.907 on MIT-BIH). MIT-BIH confidence intervals were resampled by subject, so they are wide (PPV 0.284 to 0.888).

### 7. Where the false alarms come from

<img src="figures/11_false_alarms_by_rhythm.png" width="750">

- **PhysioNet 2017:** 17.1% of normal recordings and 27.2% of "other rhythm" recordings were flagged as AF, so the device itself, not only unusual rhythms, drives the false alarms.
- **MIT-BIH:** 327 of the 406 false alarms (about 80%) came from 3 of 41 non-AF records (207, 232 and 200). Normal sinus windows were flagged only 3.8% of the time.
- **Polarity check (exploratory):** averaging each recording with an inverted copy raised the PhysioNet AUROC (0.941 to 0.966) but lowered specificity on both the internal test (0.990 to 0.961) and PhysioNet (0.797 to 0.656), so it was rejected. The model is sensitive to signal polarity.

### More figures

| | |
|---|---|
| <img src="figures/01_example_12lead.png" width="400"> | <img src="figures/02_rhythm_examples_lead_ii.png" width="400"> |
| Example 12-lead ECG in sinus rhythm | Lead II across four rhythms |
| <img src="figures/04_cleaning_before_after.png" width="400"> | <img src="figures/05_baseline_learning_curves.png" width="400"> |
| Raw vs filtered and resampled signal | Baseline CNN learning curves |

---

## ⚠️ Limitations

- **Label quality:** each ECG has one reading, and the readings differ systematically between hospitals. Scores measure agreement with those labels, not with a reference standard.
- **Record-level labels:** the residual network was designed to predict a rhythm every 1.28 s. Here its predictions are averaged over each 10-second record.
- **Four rhythm groups only:** records with other rhythms (such as pacing or ventricular rhythms) were excluded from Stage B, so the model was never trained to recognize them.
- **External data:** PhysioNet 2017 labels apply to whole recordings, and some handheld recordings may be inverted. MIT-BIH has only 47 subjects.
- **Decision threshold:** all results use the highest-probability class. A new device would need its own threshold, set on its own data.
- **One split and one training run per model.**

---

## 🔁 How to Reproduce

**1. Download the data** into `data/`:
- [A large-scale 12-lead ECG database for arrhythmia study](https://physionet.org/content/ecg-arrhythmia/1.0.0/): unzip into `data/ecg_arrhythmia/`
- [PhysioNet/CinC Challenge 2017](https://physionet.org/content/challenge-2017/1.0.0/): `training2017.zip` and `REFERENCE-v3.csv` into `data/cinc17/`
- [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/): unzip into `data/mitdb/`

**2. Create the environment:**
```bash
conda create -n ecg python=3.11 -y
conda activate ecg
pip install torch wfdb scipy numpy pandas scikit-learn matplotlib tqdm ipykernel ipywidgets
python -m ipykernel install --user --name ecg --display-name "Python (ecg)"
```

**3. Run the notebook** with the `Python (ecg)` kernel. On an Apple Silicon Mac, a full run with `RETRAIN = True` takes about 2.5 hours, mostly training the four residual networks (about 85 seconds per epoch). Cleaned data, features and models are saved to `output/` and reused on later runs.

---

## 📚 References

- Hannun AY, Rajpurkar P, Haghpanahi M, et al. Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network. *Nature Medicine*. 2019;25:65-69.
- Zheng J, Zhang J, Danioko S, et al. A 12-lead electrocardiogram database for arrhythmia research covering more than 10,000 patients. *Scientific Data*. 2020;7:48.
- Clifford GD, Liu C, Moody B, et al. AF classification from a short single lead ECG recording: the PhysioNet/Computing in Cardiology Challenge 2017. *Computing in Cardiology*. 2017;44.
- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology*. 2001;20(3):45-50.
- Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*. 2000;101(23):e215-e220.

---

## 📄 License

Licensed under [GPL-3.0](LICENSE). The residual network in Section 7 is adapted from GPL-3.0 code and was modified in December 2026 (ported to PyTorch, record-level predictions). The datasets are distributed by PhysioNet under their own licenses and are not included in this repository.
