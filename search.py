"""Find images that look like a query image, using VGG16 features.

python search.py QUERY.jpg IMAGE_FOLDER [--top 4] [--limit 0.762]
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


class FeatureExtractor:
    def __init__(self):
        from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
        from tensorflow.keras.models import Model

        base = VGG16(weights="imagenet")
        self.model = Model(inputs=base.input, outputs=base.get_layer("fc1").output)
        self.prepare = preprocess_input

    def extract(self, img):
        """Return a normalised feature with 4096 numbers."""
        x = np.asarray(img.convert("RGB").resize((224, 224)), dtype="float32")
        x = self.prepare(np.expand_dims(x, axis=0).copy())
        feature = np.asarray(self.model.predict(x, verbose=0))[0]
        return feature / np.linalg.norm(feature)


def closest(query, features, names, top=4, limit=0.762):
    """Return (name, distance) for the nearest images that are within the limit."""
    distances = np.linalg.norm(np.asarray(features) - query, axis=1)
    return [(names[i], float(distances[i]))
            for i in np.argsort(distances)[:top] if distances[i] <= limit]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("query")
    p.add_argument("folder")
    p.add_argument("--top", type=int, default=4)
    p.add_argument("--limit", type=float, default=0.762)
    a = p.parse_args()
    paths = sorted(f for f in Path(a.folder).iterdir()
                   if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        p.error("no jpg or png images in that folder")
    fe = FeatureExtractor()
    features = [fe.extract(Image.open(f)) for f in paths]
    found = closest(fe.extract(Image.open(a.query)), features, [f.name for f in paths], a.top, a.limit)
    for name, distance in found:
        print(f"{distance:.4f}  {name}")
    if not found:
        print("Nothing within the limit.")


if __name__ == "__main__":
    main()
