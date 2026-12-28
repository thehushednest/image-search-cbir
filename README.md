# Image search with VGG16 (2021)

Give it a picture and it finds the ones that look like it, even if the picture was edited.

This is work from 2021, shared as it was: a snapshot, not state of the art. The code was tidied up in 2026 so it runs on its own.

## How it works

1. VGG16 turns each image into 4,096 numbers.
2. The Euclidean distance between two images says how similar they are. Lower means closer.
3. Anything above the limit (0.762) is ignored.

## Run it

```sh
pip install -r requirements.txt
python search.py query.jpg folder-of-images
```

The first run downloads the VGG16 weights (about 550 MB).

## Results from 2021

`results/threshold-100-images.csv` holds 100 edited images searched against a set that also contained their originals. The original was found for all 100. Three searches also returned one wrong image. The limit was chosen from the same images, so expect lower results on new ones.

The test images are not included.
