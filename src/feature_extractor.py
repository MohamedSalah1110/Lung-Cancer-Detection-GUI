from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, BatchNormalization, Flatten


def build_feature_extractor():
    model = Sequential()

    model.add(Conv2D(64, 3, activation='sigmoid', padding='same',
                     input_shape=(320, 370, 1)))
    model.add(Conv2D(64, 3, activation='sigmoid', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D())

    model.add(Conv2D(32, 3, activation='sigmoid', padding='same'))
    model.add(Conv2D(32, 3, activation='sigmoid', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D())

    model.add(Conv2D(16, 3, activation='sigmoid', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D())

    model.add(Conv2D(8, 3, activation='sigmoid', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D())

    model.add(Flatten())
    return model
