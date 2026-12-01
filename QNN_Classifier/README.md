# QNN Classifiers: MovieLens SciFi vs Romance

This folder implements the quantum neural network (QNN) binary classifier from
*Quantum Machine Learning: A Hands-on Tutorial for Machine Learning Practitioners and Researchers*
(Du et al., 2025), **Section 4.5.1 "Quantum classifier"**. It runs on the same dataset as
`../Quantum_Classification_Problem/quantum_classification_problem.py`, which is `../data/movielens_sample.csv`.

## Files

| File | What it is |
|---|---|
| `qnn_classifier.ipynb` | Main notebook, already run, following the book's Steps 1–4 |
| `qnn_classifier.py` | The same code as a script. It saves figures and CSVs and shows no windows |
| `results/` | t-SNE plot, circuit diagram, training curves, confusion matrix, `results.csv`, `seed_study.csv` |

## Run

```bash
pip install pennylane scikit-learn pandas matplotlib   # once
python QNN_Classifier/qnn_classifier.py       # or open the notebook in VS Code and Run All
```

The main run takes about 1.5 minutes. The optional 5-seed study adds about 7 minutes; set `RUN_SEED_STUDY = False` to skip it.

## Model (same as the book)

* **Preprocessing:** each rating is min-max scaled to [0, π]. Labels are SciFi → −1 and Romance → +1. The first 50 % of each class is used for training and the rest for test (235 / 235 users).
* **Read-in:** `AngleEmbedding` (RX) on 4 qubits, followed by a CNOT chain.
* **Model circuit:** 4 layers of [`Rot` on every qubit + CNOT chain], 48 trainable angles, initialized as θ ~ π·N(0, 1).
* **Read-out:** ⟨Z₀⟩ ∈ [−1, 1]; the predicted class is its sign.
* **Training:** MSE loss, Adam with lr 0.01, batch size 4, 50 epochs.

Deviations from the book's printed code:

* The mini-batch slice bug is fixed. The book's `j*batch_size` skips about 3/4 of the data each epoch.
* Each batch is evaluated in one broadcast circuit call. The outputs are identical and training runs about 3× faster.
* The random seed is fixed.

## Results (test set)

| Model | Accuracy | Balanced acc. | ROC-AUC |
|---|---|---|---|
| Always predict Romance | 0.617 | 0.500 | 0.500 |
| Logistic regression (classical) | 0.621 | 0.552 | 0.632 |
| Book QNN, seed 42 | 0.596 | 0.557 | 0.578 |
| Book QNN, 5 seeds | 0.591 ± 0.021 | 0.556 ± 0.015 | 0.592 ± 0.030 |

The QNN learns weak signal: its balanced accuracy is above chance and close to logistic regression. It does not beat
the majority-class baseline on plain accuracy, and it overfits, with about 0.68 accuracy on training data against 0.59 on test.
The 4 sparse ratings overlap heavily between the two classes, unlike the book's Wine data, where the QNN exceeds 0.8.
The notebook's last section lists next steps: a class-weighted loss, early stopping, richer read-in, and cross-validation.
