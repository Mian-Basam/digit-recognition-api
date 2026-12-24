# Digit Recognition API

[![CI](https://github.com/Mian-Basam/digit-recognition-api/actions/workflows/ci.yml/badge.svg)](https://github.com/Mian-Basam/digit-recognition-api/actions/workflows/ci.yml)

A small, complete machine learning project in Python. It compares four classifiers on handwritten digits, tests the best one on unseen data and serves it through a FastAPI endpoint.

## Results

The data is scikit-learn's digits set: 1,797 grayscale images of 8x8 pixels. Models are compared with 5-fold cross-validation on 1,437 training images.

| Model | Cross-validation accuracy |
|---|---|
| Most frequent class (baseline) | 10.1% |
| Logistic regression | 96.8% |
| Random forest | 97.5% |
| **SVM with RBF kernel (selected)** | **98.0%** |

The selected model was then scored once on 360 held-out images: **98.06% accuracy, 0.98 macro F1 and 7 errors**.

### What it gets wrong

Each of the 7 mistakes is a different pair of digits, such as 4 read as 7 and 9 read as 6. With so few errors, the test set is too small to show a reliable pattern.

## Design decisions

- **Model choice uses training data only.** The test set is used once, at the end, so its score is not inflated by picking the winner on it.
- **Scaling is inside the pipeline**, so no information from the validation folds leaks into training.
- **A baseline is included**, because an accuracy figure means little without one.
- **CI enforces quality.** The tests fail if accuracy drops to 95% or lower.

## Run it

You need Python 3.13.

```bash
pip install -r requirements.txt
python train.py          # compare models, save model.joblib and metrics.json
uvicorn api:app          # start the API
pytest                   # run the tests
```

Open http://localhost:8000/docs to try the API in the browser.

```
POST /predict
{"pixels": [64 numbers from 0 to 16, row by row]}

{"digit": 7}
```

Images with the wrong size or out-of-range values return a 422 error.

## Limits

- It expects 8x8 images prepared like the training set. Photos of handwriting need cropping, centering and resizing first.
- It always returns a digit, even for an image that is not one.
- The training and test images come from the same collection, so accuracy on other handwriting may be lower.

## License

[Mian Basam Ahmad License](LICENSE): free to use and modify with credit
