import os
import numpy as np
from sklearn.datasets import load_files
from sklearn.feature_selection import SelectPercentile, chi2
from sklearn.ensemble import RandomForestClassifier

from src.preprocessing import preprocess_image
from src.segmentation import generate_markers
from src.feature_extractor import build_feature_extractor



BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(BASE_DIR, "data", "train")


def train():
    dataset = load_files(TRAIN_DIR, shuffle=False)
    images = []
    labels = dataset.target

    for path in dataset.filenames:
        img = preprocess_image(path)
        segmented = generate_markers(img)
        images.append(segmented)

    X = np.expand_dims(np.array(images), axis=-1)

    feature_extractor = build_feature_extractor()
    features = feature_extractor.predict(X)

    selector = SelectPercentile(chi2, percentile=10)
    features_selected = selector.fit_transform(features, labels)

    rf = RandomForestClassifier(n_estimators=40, random_state=42)
    rf.fit(features_selected, labels)

    return feature_extractor, selector, rf, dataset.target_names
