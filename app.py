import os
import sqlite3
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template, jsonify
from PIL import Image

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB per request
MAX_FILES = 20

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(BASE_DIR, 'static', 'samples')
SAMPLES = {'normal': 'normal_sample.jpeg', 'pneumonia': 'pneumonia_sample.jpeg'}
DB_PATH = os.path.join(BASE_DIR, 'history.db')

model = tf.keras.models.load_model(os.path.join(BASE_DIR, 'models', 'pneumonia_cnn.keras'))
IMG_SIZE = (224, 224)

# probabilities in this band are reported as UNCERTAIN
# values are provisional until theyre checked on the validation set
LOW_THRESHOLD = 0.4
HIGH_THRESHOLD = 0.6


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            filename TEXT,
            label TEXT,
            probability REAL
        )
    """)
    conn.commit()
    conn.close()


def save_result(filename, result):
    conn = get_db()
    conn.execute(
        'INSERT INTO predictions (filename, label, probability) VALUES (?, ?, ?)',
        (filename, result['label'], result['probability']),
    )
    conn.commit()
    conn.close()


def fetch_history(limit=50):
    conn = get_db()
    rows = conn.execute(
        'SELECT created_at, filename, label, probability FROM predictions '
        'ORDER BY id DESC LIMIT ?', (limit,)
    ).fetchall()
    conn.close()
    return rows


def classify(img):
    img = img.convert('RGB').resize(IMG_SIZE)
    arr = np.expand_dims(np.array(img, dtype=np.float32) / 255.0, axis=0)
    prob = float(model.predict(arr, verbose=0)[0][0])

    if LOW_THRESHOLD <= prob <= HIGH_THRESHOLD:
        label = 'UNCERTAIN'
    elif prob > HIGH_THRESHOLD:
        label = 'PNEUMONIA'
    else:
        label = 'NORMAL'
    return {'label': label, 'probability': round(prob, 4)}


def process(source, name):
    try:
        result = classify(Image.open(source))
    except Exception:
        return {'filename': name, 'error': 'Not a valid image'}
    save_result(name, result)
    return {'filename': name, **result}


def wants_json():
    return request.args.get('format') == 'json' or request.accept_mimetypes.best == 'application/json'


def error_response(message):
    if wants_json():
        return jsonify({'error': message}), 400
    return render_template('index.html', error=message), 400


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    files = [f for f in request.files.getlist('file') if f.filename]
    if not files:
        return error_response('No file selected')
    if len(files) > MAX_FILES:
        return error_response(f'Upload at most {MAX_FILES} files at a time')

    results = [process(f, f.filename) for f in files]
    if wants_json():
        return jsonify({'results': results})
    return render_template('index.html', results=results)


@app.route('/sample/<kind>')
def sample(kind):
    filename = SAMPLES.get(kind)
    if filename is None:
        return error_response('Unknown sample')

    result = process(os.path.join(SAMPLE_DIR, filename), filename)
    if wants_json():
        return jsonify(result)
    return render_template('index.html', results=[result],
                           sample_url=f'/static/samples/{filename}')


@app.route('/history')
def history():
    return render_template('history.html', rows=fetch_history())

MODEL_INFO = {
    'accuracy': 86.5,
    'auc': 0.925,
    'normal_recall': 88,
    'pneumonia_recall': 85,
    'confusion': {'tn': 207, 'fp': 27, 'fn': 57, 'tp': 333},
    'architecture': '3 Conv2D blocks (32, 64, 128 filters), each with BatchNormalization and MaxPooling, then Dense(128), Dropout(0.5), and a sigmoid output',
    'input': '224 x 224 RGB images, scaled to 0 to 1',
    'split': '4,163 training, 1,053 validation (patient-grouped, taken from train/), 624 test',
    'training': 'Adam (learning rate 1e-3), binary cross-entropy, EarlyStopping, ReduceLROnPlateau. Saved weights are from epoch 6.',
    'uncertain_band': '0.4 to 0.6 (provisional, not yet checked on the validation set)',
    'limitations': [
        'Results come from one dataset and haven\'t been checked on data from other hospitals, scanners, or patient groups.',
        'Validation accuracy swung a lot between epochs, so results can change between runs.',
        'The model misses some pneumonia cases (57 in the test set).',
        'This is for local demonstration only. It has no authentication or logging.',
    ],
}


@app.route('/model-info')
def model_info():
    return render_template('model_info.html', info=MODEL_INFO)


init_db()

if __name__ == '__main__':
    app.run(debug=True)