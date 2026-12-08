import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay

from model_metrics import evaluate_binary
from one_class_preprocessing import impute_one_class_partitions


SEED = 42
TEST_SIZE = 0.30
VALIDATION_SIZE = 0.20
targets = ["Robot_ProtectiveStop", "grip_lost"]
metadata_columns = ["Num", "Timestamp"]

df = pd.read_excel(Path(__file__).resolve().with_name("dataset.xlsx"))
df.columns = df.columns.str.strip()
missing_targets = set(targets).difference(df.columns)

if missing_targets:
    raise ValueError(f"Dataset is missing target columns: {sorted(missing_targets)}")

df = df.dropna(subset=targets).copy().reset_index(drop=True)

for target in targets:
    df[target] = pd.to_numeric(df[target], errors="raise")

    if not df[target].isin([0, 1]).all():
        raise ValueError(f"{target} must contain only binary 0/1 labels.")
    
    df[target] = df[target].astype("int64")

excluded_columns = set(targets + metadata_columns)
feature_names = [column for column in df.columns if column not in excluded_columns]

if not feature_names:
    raise ValueError("No sensor feature columns were found.")

X = df[feature_names].apply(pd.to_numeric, errors="raise")
y = df[targets].copy()
y_binary = y.max(axis=1).astype("int64")

X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y_binary)
y_binary_train_val = y_binary.loc[X_train_val.index]
X_train, X_val, y_train, y_val, y_train_binary, y_val_binary = train_test_split( X_train_val, y_train_val, y_binary_train_val, test_size=VALIDATION_SIZE, random_state=SEED, stratify=y_binary_train_val)
y_test_binary = y_test.max(axis=1).astype("int64")

train_indices = X_train.index
validation_indices = X_val.index
test_indices = X_test.index

X_train_raw = X_train.copy()
X_val_raw = X_val.copy()
X_test_raw = X_test.copy()

imputer = SimpleImputer(strategy="median")
X_train = pd.DataFrame(imputer.fit_transform(X_train), index=train_indices, columns=feature_names)
X_val = pd.DataFrame(imputer.transform(X_val), index=validation_indices, columns=feature_names)
X_test = pd.DataFrame(imputer.transform(X_test),index=test_indices,columns=feature_names)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

y_train_np = y_train.to_numpy(dtype=np.float32)
y_val_np = y_val.to_numpy(dtype=np.float32)
y_test_np = y_test.to_numpy(dtype=np.float32)

normal_imputer, X_train_normal, X_val_one_class, X_test_one_class = (impute_one_class_partitions(X_train_raw, y_train_binary, X_val_raw, X_test_raw))

print(f"Rows with labels: {len(df)}")
print(
    "Split sizes (train/validation/test): "
    f"{len(X_train)}/{len(X_val)}/{len(X_test)}"
)

print(
    "Combined faults (train/validation/test): "
    f"{int(y_train_binary.sum())}/{int(y_val_binary.sum())}/{int(y_test_binary.sum())}"
)

print(f"Normal training rows: {len(X_train_normal)}")
print(f"Sensor features: {len(feature_names)}")


def evaluate_test_predictions(y_true: np.ndarray, scores: np.ndarray, threshold: float, model_name: str) -> tuple[pd.DataFrame, np.ndarray]:
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=float)
    predictions = (scores >= threshold).astype(np.int64)
    baseline_scores = np.zeros_like(scores)

    def metric_row(name: str, row_scores: np.ndarray, row_threshold: float) -> dict:
        metrics = evaluate_binary(y_true, row_scores, row_threshold)
        return {
            "Model": name,
            "Threshold": row_threshold,
            "Precision": metrics["precision"],
            "Recall": metrics["recall"],
            "F1": metrics["f1"],
            "F2": metrics["f2"],
            "FPR": metrics["false_positive_rate"],
            "AP": metrics["average_precision"],
            "Accuracy": metrics["accuracy"],
        }

    baseline_row = metric_row("Always normal", baseline_scores, 0.5)
    baseline_row["Threshold"] = np.nan
    summary = pd.DataFrame(
        [baseline_row, metric_row(model_name, scores, threshold)]
    )

    print(f"Test samples: {len(y_true)}")
    print(f"Normal samples: {int((y_true == 0).sum())}")
    print(f"Fault samples: {int((y_true == 1).sum())}")
    print(f"Fault prevalence: {y_true.mean():.2%}")
    return summary, predictions


def plot_test_confusion_matrix(y_true: np.ndarray,scores: np.ndarray,threshold: float,title: str) -> None:
    predictions = (np.asarray(scores, dtype=float) >= threshold).astype(np.int64)
    display = ConfusionMatrixDisplay.from_predictions(
        np.asarray(y_true, dtype=np.int64),
        predictions,
        labels=[0, 1],
        display_labels=["Normal", "Fault"],
        cmap="Blues",
        colorbar=False,
    )
    display.ax_.set_title(f"{title}: test confusion matrix")
    plt.tight_layout()
    plt.show()


def plot_test_precision_recall(y_true: np.ndarray,scores: np.ndarray,title: str) -> None:
    y_true = np.asarray(y_true, dtype=np.int64)
    display = PrecisionRecallDisplay.from_predictions(
        y_true,
        np.asarray(scores, dtype=float),
        name=title,
    )

    display.ax_.axhline(
        y_true.mean(),
        color="gray",
        linestyle="--",
        label="Fault prevalence",
    )

    display.ax_.legend()
    display.ax_.set_title(f"{title}: test precision-recall curve")
    plt.tight_layout()
    plt.show()


def save_threshold_metadata(model_dir: Path,threshold: float,metadata: dict | None = None) -> Path:
    output_path = model_dir / "threshold.json"
    payload = {"selected_threshold": float(threshold)}
    if metadata:
        if "selected_threshold" in metadata:
            raise ValueError("metadata cannot override selected_threshold.")
        payload.update(metadata)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def save_test_outputs(model_name: str,summary: pd.DataFrame,y_true: np.ndarray,predictions: np.ndarray,scores: np.ndarray,threshold: float,additional_outputs: dict | None = None,results_dir: Path = Path("results")) -> tuple[Path, Path]:
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = results_dir / f"{model_name}_metrics.csv"
    outputs_path = results_dir / f"{model_name}_test_outputs.npz"
    summary.to_csv(metrics_path, index=False)

    outputs = {
        "y_true": np.asarray(y_true, dtype=np.int64),
        "y_pred": np.asarray(predictions, dtype=np.int64),
        "scores": np.asarray(scores, dtype=float),
        "threshold": np.asarray(threshold),
    }

    if additional_outputs:
        overlap = outputs.keys() & additional_outputs.keys()
        if overlap:
            raise ValueError(f"Additional outputs duplicate standard fields: {sorted(overlap)}")
        
        outputs.update(additional_outputs)
        
    np.savez_compressed(outputs_path, **outputs)
    return metrics_path, outputs_path