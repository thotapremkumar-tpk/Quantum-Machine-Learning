#!/usr/bin/env python
# coding: utf-8
"""Book QNN classifier (Du et al. 2025, Sec. 4.5.1) on movielens_sample.csv.

Script version of qnn_classifier.ipynb. Run from anywhere:
    python QNN_Classifier/qnn_classifier.py
Figures and CSVs are written to QNN_Classifier/results/.
"""
import matplotlib
matplotlib.use("Agg")  # headless: figures are saved, not shown
import warnings
warnings.filterwarnings("ignore", message=".*non-interactive.*")


# ---------------------------------------------------------------------------
# QNN Classifier from the Book — MovieLens SciFi vs Romance
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 0. Setup
# ---------------------------------------------------------------------------
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay

import pennylane as qml
from pennylane import numpy as np
import numpy as onp   # plain NumPy, for scikit-learn metrics
from pennylane.optimize import AdamOptimizer
import matplotlib.pyplot as plt

# Folder layout: this file lives in Quantum-Machine-Learning/QNN_Classifier/,
# the dataset is in Quantum-Machine-Learning/data/ (shared with every model).
HERE = Path(__file__).resolve().parent
DATA_PATH = HERE.parent / "data" / "movielens_sample.csv"   # shared dataset folder
RESULTS_DIR = HERE / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Hyperparameters: exactly the book's values (Sec. 4.5.1)
SPLIT_RATIO = 0.5
N_LAYER = 4
LR = 0.01
BATCH_SIZE = 4
N_EPOCH = 50
SEED = 42

print("PennyLane", qml.__version__, "| scikit-learn", sklearn.__version__)
print("Dataset:", DATA_PATH.relative_to(HERE.parent))

# ---------------------------------------------------------------------------
# Step 1 — Dataset preparation
# ---------------------------------------------------------------------------
FEATURES = ["Movie 1 (Sci-Fi)", "Movie 2 (Sci-Fi)", "Movie 3 (Romance)", "Movie 4 (Romance)"]
CLASS_NAMES = {-1: "SciFi", 1: "Romance"}


def load_movielens(path=DATA_PATH, split_ratio=SPLIT_RATIO):
    df = pd.read_csv(path)
    feat = df[FEATURES].to_numpy(dtype=float)
    names = df["Preferred Category"].astype(str).str.strip().str.lower()
    if not names.isin(["scifi", "romance"]).all():
        raise ValueError("Only SciFi and Romance labels are supported.")
    label = (names == "romance").to_numpy().astype(int)   # SciFi = 0, Romance = 1 (as in the repo VQC)

    # normalization to [0, pi]  (book: feat = pi * (feat - min) / ptp)
    feat = np.pi * (feat - np.min(feat, axis=0, keepdims=True)) / np.ptp(feat, axis=0, keepdims=True)

    index_c0 = label == 0
    index_c1 = label == 1

    label = label * 2 - 1   # {0, 1} -> {-1, +1}

    n_c0 = sum(index_c0)
    n_c1 = sum(index_c1)

    X_train = np.concatenate((feat[index_c0][:int(split_ratio * n_c0)], feat[index_c1][:int(split_ratio * n_c1)]), axis=0)
    y_train = np.concatenate((label[index_c0][:int(split_ratio * n_c0)], label[index_c1][:int(split_ratio * n_c1)]), axis=0)
    X_test = np.concatenate((feat[index_c0][int(split_ratio * n_c0):], feat[index_c1][int(split_ratio * n_c1):]), axis=0)
    y_test = np.concatenate((label[index_c0][int(split_ratio * n_c0):], label[index_c1][int(split_ratio * n_c1):]), axis=0)

    # data are inputs, not trainable parameters
    return tuple(np.array(a, requires_grad=False) for a in (X_train, y_train, X_test, y_test))


X_train, y_train, X_test, y_test = load_movielens()

for name, y in [("train", y_train), ("test", y_test)]:
    print(f"{name:5s}: {len(y)} users | SciFi (-1): {int(np.sum(y == -1))} | Romance (+1): {int(np.sum(y == 1))}")
print("Feature range after scaling:", float(X_train.min()), "to", round(float(X_train.max()), 4))

# ---------------------------------------------------------------------------
# t-SNE view of the training data
# ---------------------------------------------------------------------------
def visualize_dataset(X, y):
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    movie_tsne = tsne.fit_transform(np.array(X, requires_grad=False))

    plt.figure(figsize=(6.5, 5))
    for label in np.unique(y):
        indices = y == label
        plt.scatter(movie_tsne[indices, 0], movie_tsne[indices, 1], edgecolor="black", s=20,
                    label=f"Class {int(label)} ({CLASS_NAMES[int(label)]})")

    plt.title("t-SNE visualization of MovieLens sample (SciFi vs Romance)")
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "tsne_train.png", dpi=150)
    plt.show()


visualize_dataset(X_train, y_train)

# ---------------------------------------------------------------------------
# Step 2 — Data encoding (quantum read-in)
# ---------------------------------------------------------------------------
def data_encoding(x):
    n_qubit = x.shape[-1]          # book: len(x); shape[-1] also works for a batch of samples
    qml.AngleEmbedding(features=x, wires=range(n_qubit), rotation="X")
    for i in range(n_qubit):
        if i + 1 < n_qubit:
            qml.CNOT(wires=[i, i + 1])

# ---------------------------------------------------------------------------
# Step 3 — Building the quantum classifier
# ---------------------------------------------------------------------------
def classifier(param, x=None):
    data_encoding(x)
    n_layer, n_qubit = param.shape[0], param.shape[1]
    for i in range(n_layer):
        for j in range(n_qubit):
            qml.Rot(param[i, j, 0], param[i, j, 1], param[i, j, 2], wires=j)
        for j in range(n_qubit):
            if j + 1 < n_qubit:
                qml.CNOT(wires=[j, j + 1])
    return qml.expval(qml.PauliZ(0))


n_qubit = X_train.shape[1]
dev = qml.device("default.qubit", wires=n_qubit)
circuit = qml.QNode(classifier, dev)

np.random.seed(SEED)
demo_param = np.pi * np.random.randn(N_LAYER, n_qubit, 3)
print(qml.draw(circuit, decimals=2)(demo_param, X_train[0]))
print("\nTrainable parameters:", demo_param.size)

fig, ax = qml.draw_mpl(circuit)(demo_param, X_train[0])
fig.suptitle(f"Book QNN classifier: {n_qubit} qubits, {N_LAYER} layers")
fig.savefig(RESULTS_DIR / "circuit_diagram.png", dpi=150, bbox_inches="tight")
plt.show()

# ---------------------------------------------------------------------------
# Step 4 — Training and evaluation
# ---------------------------------------------------------------------------
def mse_loss(predict, label):
    return np.mean((predict - label) ** 2)


def cost(param, circuit, X, y):
    # Book: loop over samples and stack circuit(param, x=X[i]).
    # Here the whole batch goes in one broadcast call: same values, faster.
    exp = circuit(param, x=X)
    return mse_loss(exp, y)


def accuracy(predicts, labels):
    assert len(predicts) == len(labels)
    return np.sum((np.sign(predicts) * labels + 1) / 2) / len(predicts)


def train_qnn(seed=SEED, n_layer=N_LAYER, lr=LR, batch_size=BATCH_SIZE, n_epoch=N_EPOCH, verbose=True):
    np.random.seed(seed)
    param = np.pi * np.random.randn(n_layer, n_qubit, 3)        # book initialization
    opt = AdamOptimizer(lr)

    history = {"cost_train": [], "cost_test": [], "acc_train": [], "acc_test": []}
    for i in range(n_epoch):
        index = np.random.permutation(len(X_train))
        feat_train, label_train = X_train[index], y_train[index]
        for j in range(0, len(X_train), batch_size):
            feat_train_batch = feat_train[j:j + batch_size]       # fixed slice (see top of notebook)
            label_train_batch = label_train[j:j + batch_size]
            param = opt.step(lambda v: cost(v, circuit, feat_train_batch, label_train_batch), param)

        # compute cost and accuracy on the full train and test sets
        pred_train = circuit(param, x=X_train)
        pred_test = circuit(param, x=X_test)
        history["cost_train"].append(float(mse_loss(pred_train, y_train)))
        history["cost_test"].append(float(mse_loss(pred_test, y_test)))
        history["acc_train"].append(float(accuracy(pred_train, y_train)))
        history["acc_test"].append(float(accuracy(pred_test, y_test)))

        if verbose and (i == 0 or (i + 1) % 5 == 0):
            print(f"Epoch {i + 1:2d} | train cost {history['cost_train'][-1]:.4f} | test cost {history['cost_test'][-1]:.4f} "
                  f"| train acc {history['acc_train'][-1]:.3f} | test acc {history['acc_test'][-1]:.3f}")
    return param, history


param, history = train_qnn()

# ---------------------------------------------------------------------------
# Training curves (book Figure 4.14 layout)
# ---------------------------------------------------------------------------
plt.figure(figsize=(12, 5))
epochs = np.arange(N_EPOCH) + 1

plt.subplot(1, 2, 1)
plt.plot(epochs, history["cost_train"], label="Training Cost", marker="o", markersize=3)
plt.plot(epochs, history["cost_test"], label="Test Cost", marker="o", markersize=3)
plt.title("Cost Over Epochs")
plt.xlabel("Epochs")
plt.ylabel("Cost (MSE)")
plt.legend()
plt.grid()

plt.subplot(1, 2, 2)
plt.plot(epochs, history["acc_train"], label="Training Accuracy", marker="o", markersize=3)
plt.plot(epochs, history["acc_test"], label="Test Accuracy", marker="o", markersize=3)
plt.axhline(np.mean(y_test == 1), color="gray", linestyle="--", label="Always predict Romance")
plt.title("Accuracy Over Epochs")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig(RESULTS_DIR / "training_curves.png", dpi=150)
plt.show()

# ---------------------------------------------------------------------------
# 5. Test-set evaluation
# ---------------------------------------------------------------------------
def evaluate(scores, y):
    # scikit-learn needs plain NumPy arrays: PennyLane tensors trigger a false
    # "y_pred contains classes not in y_true" warning in its label check.
    scores = onp.asarray(scores, dtype=float)
    y = onp.asarray(y, dtype=int)
    pred = onp.where(scores >= 0, 1, -1)
    return {
        "accuracy": float(np.mean(pred == y)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, scores)),
    }


qnn_test = evaluate(np.array(circuit(param, x=X_test)), y_test)
qnn_train = evaluate(np.array(circuit(param, x=X_train)), y_train)

majority = {"accuracy": float(np.mean(y_test == 1)), "balanced_accuracy": 0.5, "roc_auc": 0.5}

logreg = LogisticRegression().fit(np.array(X_train), np.array(y_train))
logreg_test = evaluate(logreg.decision_function(np.array(X_test)), y_test)

results = pd.DataFrame(
    [
        {"model": "Majority class (always Romance)", "params": 0, **majority},
        {"model": "Logistic regression (classical)", "params": n_qubit + 1, **logreg_test},
        {"model": f"Book QNN ({N_LAYER} layers), train set", "params": param.size, **qnn_train},
        {"model": f"Book QNN ({N_LAYER} layers), test set", "params": param.size, **qnn_test},
    ]
).round(3)
results.to_csv(RESULTS_DIR / "results.csv", index=False)
print(results.to_string(index=False))
pred_test = onp.where(onp.asarray(circuit(param, x=X_test), dtype=float) >= 0, 1, -1)
cm = confusion_matrix(onp.asarray(y_test, dtype=int), pred_test, labels=[-1, 1])
disp = ConfusionMatrixDisplay(cm, display_labels=["SciFi (-1)", "Romance (+1)"])
disp.plot(cmap="Blues", colorbar=False)
plt.title("Book QNN: test-set confusion matrix")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)
plt.show()

for k, name in [(0, "SciFi"), (1, "Romance")]:
    print(f"Recall {name:7s}: {cm[k, k] / cm[k].sum():.3f}  ({cm[k, k]}/{cm[k].sum()})")

# ---------------------------------------------------------------------------
# 6. Seed study
# ---------------------------------------------------------------------------
RUN_SEED_STUDY = True
SEEDS = [0, 1, 2, 3, 4]

if RUN_SEED_STUDY:
    rows = []
    for s in SEEDS:
        p_s, h_s = train_qnn(seed=s, verbose=False)
        m = evaluate(np.array(circuit(p_s, x=X_test)), y_test)
        rows.append({"seed": s, "final_train_acc": h_s["acc_train"][-1], **m})
        print(f"seed {s}: train acc {h_s['acc_train'][-1]:.3f} | test acc {m['accuracy']:.3f} "
              f"| balanced {m['balanced_accuracy']:.3f} | AUC {m['roc_auc']:.3f}")
    seed_df = pd.DataFrame(rows)
    seed_df.to_csv(RESULTS_DIR / "seed_study.csv", index=False)
    summary = seed_df[["accuracy", "balanced_accuracy", "roc_auc"]].agg(["mean", "std"]).round(3)
    print(summary)

# ---------------------------------------------------------------------------
# 7. Summary
# ---------------------------------------------------------------------------
