# Quantum-Machine-Learning

Quantum classifiers that predict a user's preferred movie category (SciFi vs Romance) from four movie ratings.

## Layout

```
data/                              shared dataset (used by every model)
  movielens_sample.csv
  movielens_sample.xlsx
Quantum_Classification_Problem/    variational quantum classifier + classical baseline
  quantum_classification_problem.py / .ipynb
  classical_classification_problem.py
  Model_Comparison_Report.pdf
  Reuploading_Experiment_Report.pdf
  Quantum_Movie_Classifier.pptx
QNN_Classifier/                    quantum neural networks
  qnn_classifier.py / .ipynb       QNN from Du et al. 2025, Sec. 4.5.1
  results/
requirements.txt
```

Each folder has its own README. Install dependencies with `pip install -r requirements.txt`.
