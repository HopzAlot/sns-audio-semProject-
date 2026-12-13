# Baig's part: data, preprocessing, features

Run from the repo root:
```bash
python baig/py/extract_real.py       # source recordings -> data/raw/ (~2.1 GB)
python baig/py/make_dataset.py       # 2 s clips, 70/15/15 split -> data/clips/
python baig/py/build_features.py     # data/features/{train,val,test}.mat
python baig/py/filter_plots.py
python baig/py/feature_plots.py
python baig/py/make_demo_samples.py  # demo/samples/
python baig/py/test_format.py        # check the files load in the classifier
```
`make_dataset.py` makes synthetic stand-in clips if `data/raw` is empty.
