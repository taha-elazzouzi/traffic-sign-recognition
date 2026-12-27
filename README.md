# Traffic Sign Recognition (PyTorch + Streamlit)

Classifies a cropped traffic-sign image. It is a classifier, not a detector.
The two datasets are isolated by name and must not be compared directly because
their classes differ.

## Datasets

| Dataset | Source | Classes | Processed data | Models |
|---|---|---|---|---|
| `allemagne` | GTSRB (43 official classes) | from GTSRB metadata | `data/processed/allemagne/` | `artifacts/models/allemagne/` |
| `maroc` | Moroccan Traffic Sign Detection | from the parquet metadata, after rare-class filtering | `data/processed/maroc/` | `artifacts/models/maroc/` |

The existing `gtsrb10` results are preserved under `artifacts/evaluation/gtsrb10/`
and `artifacts/models/gtsrb10/`.

## Preserved GTSRB 10-class results

These values come from `artifacts/evaluation/gtsrb10/comparison.csv`.

| Model | Test accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Errors / test images |
|---|---:|---:|---:|---:|---:|---:|
| Custom CNN | 99.34% | 99.44% | 99.37% | 99.40% | 99.34% | 38 / 5,730 |
| MobileNetV3-Small | 98.62% | 98.87% | 98.83% | 98.85% | 98.62% | 79 / 5,730 |

## Windows setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The project uses `num_workers=0` on Windows. For the RTX 3050 4 GB, use
`--batch-size 16` if the configured batch size does not fit.

## Exact commands

```powershell
# Download
python -m src.data.download --dataset allemagne --source github
python -m src.data.download --dataset maroc

# Prepare and inspect
python -m src.data.prepare --dataset allemagne
python -m src.data.prepare --dataset maroc
python -m src.data.explore --dataset allemagne
python -m src.data.explore --dataset maroc

# Train from scratch
python -m src.training.train --dataset allemagne --model cnn --batch-size 16
python -m src.training.train --dataset allemagne --model mobilenet_v3 --batch-size 16
python -m src.training.train --dataset maroc --model cnn --batch-size 16
python -m src.training.train --dataset maroc --model mobilenet_v3 --batch-size 16

# Evaluate
python -m src.evaluation.evaluator --dataset allemagne
python -m src.evaluation.evaluator --dataset maroc

# MLflow (one experiment per dataset, SQLite database mlflow.db)
python mlflow/log_runs.py --dataset allemagne
python mlflow/log_runs.py --dataset maroc

# Prediction and video
python -m src.inference.predictor image.png --dataset allemagne --model best
python -m src.inference.video --dataset allemagne --model best
python -m src.inference.video --dataset maroc --model best

# Application and tests
streamlit run app.py
python -m pytest -q
```

`--model best` uses `artifacts/models/<dataset>/best.pt`. The MLflow script
chooses this file by validation loss, never by test accuracy.

## Maroc preparation

The Maroc source is
[afyfbadreddine77/moroccan-traffic-signs](https://huggingface.co/datasets/afyfbadreddine77/moroccan-traffic-signs).
The downloaded Parquet files contain train, validation and test splits, embedded
images, 71 class labels and COCO-format boxes. Preparation crops each box,
preserves the source split and checks image ids and image hashes for duplicates
across splits. The prepared manifest contains 12,842 cropped signs:
10,251 train, 1,317 validation and 1,274 test.

`config/maroc.yaml` sets `data.rare_class_threshold: 50`. Classes below this
threshold are excluded and listed in
`data/processed/maroc/rare_classes.csv`. The threshold is configurable; the
actual excluded list is produced from the downloaded dataset. With a threshold
of 50, 21 classes are excluded and 50 are retained:
`airport`, `buses-only`, `domestic-animals`, `end-of-bicycles-only`,
`end-of-buses-only`, `end-of-prohibition`,
`falling-rocks-or-debris-right`, `gas-station`,
`give-way-to-oncoming-traffic`, `maximum-speed-limit-10`,
`minimum-safe-distance`, `no-bicycles`, `no-motor-vehicles`,
`no-motor-vehicles-except-motorcycles`, `no-motorcycles`,
`no-overtaking-by-heavy-goods-vehicles`, `no-pedestrians`,
`priority-route-at-intersection`, `road-narrows-left`,
`road-narrows-right`, `two-way-traffic`.

The threshold keeps classes with at least 50 annotated boxes before the
train/validation/test split. This avoids training very small classes whose
validation and test subsets would be too unstable.

## Licence and attribution

The Maroc dataset is released under **CC BY-NC-SA 4.0** (non-commercial,
share-alike). It is based largely on the Mapillary Traffic Sign Dataset.
Please cite:

```bibtex
@inproceedings{ertler2020mapillary,
  title     = {The Mapillary Traffic Sign Dataset for Detection and Classification on a Global Scale},
  author    = {Ertler, Christian and Mislej, Jerneja and Ollmann, Tobias and Porzi, Lorenzo and Neuhold, Gerhard and Kuang, Yubin},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2020}
}
```

The GTSRB source is https://benchmark.ini.rub.de/gtsrb_dataset.html.

## Method

- Input: 64x64 RGB, ImageNet normalization.
- Validation: GTSRB uses 20% of physical-sign tracks per class. Maroc preserves
  the train/validation/test splits supplied by the source.
- CNN: configurable convolution blocks and dense classifier.
- MobileNetV3-Small: ImageNet pretrained weights, a new output layer and
  validation-selected checkpoint.
- Training: AdamW, cross-entropy, plateau scheduler and early stopping.
- Inference: predictions below 70% confidence are reported as uncertain.

## Limitations

The app needs a cropped sign. Softmax confidence can be high for an image that
is not a traffic sign. Scores from Allemagne and Maroc are not directly
comparable because their class sets differ.
