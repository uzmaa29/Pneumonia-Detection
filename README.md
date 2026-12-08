# pneumonia detection from chest x-rays

a deep learning project that sorts chest x-ray images into **NORMAL**, **PNEUMONIA** or **UNCERTAIN**. it has a keras cnn i trained from scratch, a flask web app that runs it, and my earlier fastai resnet50 notebook for reference.

> **for educational use only.** this is not a medical tool and should never be used to diagnose pneumonia or decide treatment.

**video demo:** [PLACEHOLDER: add link or embed here]

## features

- **upload one or more x-rays** and get a prediction for each (up to 20 files at once).
- **try a sample x-ray** in one click (one normal and one pneumonia example are included).
- **uncertain band:** if the prediction is between 0.4 and 0.6, it says UNCERTAIN instead of forcing an answer. these thresholds are provisional.
- **prediction history** at `/history`, saved in a local sqlite database.
- **model info page** at `/model-info` with test metrics, confusion matrix and limitations.
- **json api** if you want to use it from another program (see below).

## repository contents

| file | purpose |
| --- | --- |
| `app.py` | flask app: upload, samples, history, model info and json endpoints |
| `templates/index.html` | upload page with results |
| `templates/history.html` | prediction history page |
| `templates/model_info.html` | model info page |
| `models/pneumonia_cnn.keras` | trained keras model the app uses |
| `static/samples/` | two sample x-rays for the sample buttons |
| `notebooks/pneumonia_cnn.ipynb` | keras cnn: data loading, patient-grouped split, training, test evaluation (colab) |
| `notebooks/pneumonia_prediction.ipynb` | fastai resnet50 notebook (my earlier experiment, for reference) |
| `requirements.txt` | python packages for the app |

## dataset

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) by Paul Mooney on kaggle. check the dataset page for its license and terms.

## how the keras cnn works

- **input:** 224 x 224 rgb images, scaled to 0 to 1.
- **model:** three conv2d blocks (32, 64, 128 filters), each with batchnormalization and maxpooling, then flatten, dense(128), dropout(0.5) and a sigmoid output.
- **augmentation:** small rotation, zoom and horizontal flip, only during training.
- **class imbalance:** class weights calculated from the training set.
- **split:** validation comes from `train/` with a patient-grouped split, so no patient shows up in both training and validation. the `test/` folder is used only once, for the final evaluation.
- **training:** adam (learning rate 1e-3), binary cross-entropy, earlystopping, reducelronplateau and modelcheckpoint.

split sizes: 4,163 training, 1,053 validation and 624 test images.

## results

trained on google colab with a t4 gpu. the saved weights are from epoch 6, which had the best validation loss.

**test set (624 images, not used for training or tuning):**

| metric | value |
| --- | --- |
| accuracy | 86.5% |
| auc | 0.925 |
| normal recall | 88% (207 of 234) |
| pneumonia recall | 85% (333 of 390) |

confusion matrix (rows are true labels):

| | predicted normal | predicted pneumonia |
| --- | --- | --- |
| **true normal** | 207 | 27 |
| **true pneumonia** | 57 | 333 |

my earlier fastai run showed 97.57%, but in that split images from the same patients were in both training and validation, so it made the model look better than it is. the numbers above are the real ones.

## limitations

- everything comes from one dataset. i haven't checked it on data from other hospitals, scanners or patient groups.
- validation accuracy jumped around a lot between epochs, so results can change from run to run.
- the model misses some pneumonia cases (57 in the test set). in a clinical setting those misses matter the most.
- i haven't checked the uncertain band (0.4 to 0.6) against the validation set yet.
- the flask app is for local demos only. it has no authentication and debug mode is on.

## run the flask app

needs python 3.12.

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1        # windows powershell
pip install -r requirements.txt
python app.py
```

open http://127.0.0.1:5000. the first run creates `history.db` in the project folder.

## json api

add `?format=json` to a url, or send the header `Accept: application/json`.

- `POST /predict` with one or more files under the form field `file` returns `{"results": [...]}`.
- `GET /sample/normal` or `GET /sample/pneumonia` returns one result object.

each result has `filename`, `label` and `probability`, or an `error` message if a file isn't a valid image.

## train the model

1. open `notebooks/pneumonia_cnn.ipynb` in google colab.
2. pick a gpu runtime (runtime → change runtime type → t4 gpu).
3. put your kaggle api key in `kaggle.json` at `/content/`. don't commit this file.
4. run the cells in order. the notebook downloads the dataset, trains the model, evaluates on the test set and saves `pneumonia_cnn.keras`. move that file to `models/` before running the app.

## tech stack

python · tensorflow / keras · flask · numpy · pillow · sqlite · pandas · scikit-learn · fastai (reference notebook) · google colab · kaggle api
