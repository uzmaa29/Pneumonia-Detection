import os
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template, jsonify
from PIL import Image

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10 MB upload limit

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(BASE_DIR, 'static', 'samples')
SAMPLES = {'normal': 'normal_sample.jpeg', 'pneumonia': 'pneumonia_sample.jpeg'}

model = tf.keras.models.load_model(os.path.join(BASE_DIR, 'models', 'pneumonia_cnn.keras'))
IMG_SIZE = (224, 224)

# probabilities in this band are reported as UNCERTAIN
# values are provisional until theyre checked on the validation set
LOW_THRESHOLD = 0.4
HIGH_THRESHOLD = 0.6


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


def describe(result):
    return f"{result['label']} (probability of pneumonia: {result['probability']:.2%})"


def wants_json():
    return request.args.get('format') == 'json' or request.accept_mimetypes.best == 'application/json'


def error_response(message):
    if wants_json():
        return jsonify({'error': message}), 400
    return render_template('index.html', result=message), 400


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    file = request.files.get('file')
    if file is None or file.filename == '':
        return error_response('No file selected')

    try:
        result = classify(Image.open(file))
    except Exception:
        return error_response('That file is not a valid image.')

    if wants_json():
        return jsonify(result)
    return render_template('index.html', result=describe(result))


@app.route('/sample/<kind>')
def sample(kind):
    filename = SAMPLES.get(kind)
    if filename is None:
        return error_response('Unknown sample')

    result = classify(Image.open(os.path.join(SAMPLE_DIR, filename)))
    if wants_json():
        return jsonify(result)
    return render_template('index.html', result=describe(result),
                           sample_url=f'/static/samples/{filename}')


if __name__ == '__main__':
    app.run(debug=True)