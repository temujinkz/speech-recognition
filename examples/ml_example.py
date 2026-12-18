"""
This example demonstrates how to use `NN` model ( any ML model in general) from
`speechemotionrecognition` package
"""
from common import _CLASS_LABELS, extract_data
from speechemotionrecognition.mlmodel import NN
from speechemotionrecognition.utilities import get_feature_vector_from_mfcc


def ml_example():
    to_flatten = True
    x_train, x_test, y_train, y_test, _ = extract_data(flatten=to_flatten)
    model = NN()
    print('Starting', model.name)
    model.train(x_train, y_train)
    model.evaluate(x_test, y_test)
    filename = '../dataset/Sad/09b03Ta.wav'
    predicted = int(model.predict_one(
        get_feature_vector_from_mfcc(filename, flatten=to_flatten))[0])
    print('Sample %s -> predicted %s (actual Sad)'
          % (filename.split('/')[-1], _CLASS_LABELS[predicted]))


if __name__ == "__main__":
    ml_example()
