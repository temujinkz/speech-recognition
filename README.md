# Speech Emotion Recognition

Classifies the emotion in a short speech clip (Neutral, Angry, Happy, Sad) from its audio. Each clip is turned into MFCC features, then classified either by classic ML models (SVM, Random Forest, MLP) or deep learning models (CNN, LSTM). Trained on the Berlin [Emo-DB](http://www.emodb.bilderbar.info/download/) dataset, whose clips are included in `dataset/`.

![Training the MLP model and predicting one clip](docs/demo.png)

> Based on [harry-7/speech-emotion-recognition](https://github.com/harry-7/speech-emotion-recognition) by Hemanth Kumar Veeranki (MIT, see `LICENSE`).

## Quick start

```bash
pip install -r requirements.txt
cd examples
python ml_example.py      # MLP, trains in seconds, no GPU needed
python cnn_example.py     # CNN (needs TensorFlow/Keras)
python lstm_example.py    # LSTM (needs TensorFlow/Keras)
```

Python 3. The classic ML example only needs `numpy`, `scipy`, `scikit-learn` and `speechpy`; TensorFlow is only for the CNN and LSTM examples. Pretrained CNN and LSTM weights are in `models/`.

No API keys or environment variables are needed.

## How it works

1. **Load** every `.wav` under `dataset/<Label>/` (`utilities.get_data`).
2. **Featurize**: pad or trim each clip to the same length and compute MFCCs with `speechpy` (`utilities.get_feature_vector_from_mfcc`).
3. **Train** a model on an 80/20 train/test split (`examples/common.py`).
4. **Evaluate**: print accuracy and a confusion matrix (rows are the actual label, columns the prediction).

## Project structure

```
speechemotionrecognition/
  __init__.py     Model base class: train / predict / evaluate
  utilities.py    reading WAV files, MFCC features, building the dataset
  mlmodel.py      SVM, RandomForest and NN (MLP) on flattened MFCCs
  dnn.py          CNN and LSTM models (Keras)
examples/         one runnable script per model, plus shared data loading
dataset/          Emo-DB clips, one folder per emotion
models/           saved CNN / LSTM weights
docs/             Sphinx API docs (open docs/html/index.html)
```

## Use it from code

```python
from speechemotionrecognition.mlmodel import NN
from speechemotionrecognition.utilities import get_feature_vector_from_mfcc

model = NN()
model.train(x_train, y_train)
model.predict_one(get_feature_vector_from_mfcc("clip.wav", flatten=True))
```
