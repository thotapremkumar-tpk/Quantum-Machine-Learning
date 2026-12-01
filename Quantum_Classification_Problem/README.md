# Quantum Classification Problem: Variational Quantum Classifier

A variational quantum circuit (PennyLane, 4 qubits) that predicts a user's preferred movie category
(SciFi vs Romance) from four movie ratings, with a classical baseline for comparison.
The dataset is shared with the QNN folder: `../data/movielens_sample.csv`.

## Files

| File | What it is |
|---|---|
| `quantum_classification_problem.py` | The quantum classifier (data re-uploading circuit, 3 layers) |
| `quantum_classification_problem.ipynb` | Notebook version for Colab or Jupyter (last run with 7 layers) |
| `classical_classification_problem.py` | Classical baseline (gradient-boosted trees) on the same data |
| `Model_Comparison_Report.pdf` | Quantum vs classical comparison report |
| `Reuploading_Experiment_Report.pdf` | Final report of the re-uploading experiment (3, 5 and 7 layers) |
| `Quantum_Movie_Classifier.pptx` | Presentation slides |
| `outputs/` | Saved plots (`quantum/`, `classical/`); not tracked by git |

## Run

```bash
pip install -r requirements.txt                                        # once, from the repo root
python Quantum_Classification_Problem/quantum_classification_problem.py
python Quantum_Classification_Problem/classical_classification_problem.py
```

Both scripts find the dataset and write their plots relative to their own location, so they work from any folder.

## Note on accuracy

The scripts train and report accuracy on all 470 users, so the printed accuracy is **training accuracy**.
`Reuploading_Experiment_Report.pdf` shows that on held-out users this model scores about 57% at every depth
(majority-class baseline: 61.7%).
