"""So sánh hai baseline ngoại tuyến với gói SVM đang triển khai."""

import argparse
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC

from src.features import HOGConfig
from train import MODELS_DIR, OUTPUTS_DIR, build_feature_matrix, find_class_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data/raw")
    args = parser.parse_args()
    root = find_class_root(args.data_dir)
    bundle = joblib.load(MODELS_DIR / "inference_bundle.joblib")
    config = HOGConfig.from_dict(bundle["model_info"]["hog_config"])
    split = pd.read_csv(OUTPUTS_DIR / "experiment_split.csv")
    if split["sha256"].duplicated().any() or split["file"].duplicated().any():
        raise ValueError("Danh sách phân tập chứa ảnh trùng.")
    frames = {}
    for name in ("train", "test"):
        frame = split.loc[split["split"] == name].copy()
        frame["path"] = [root / file for file in frame["file"]]
        for path, digest in zip(frame["path"], frame["sha256"]):
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Ảnh đã thay đổi: {path}")
        raw = build_feature_matrix(frame, config)
        frames[name] = (frame, bundle["scaler"].transform(raw))

    train, x_train = frames["train"]
    test, x_test = frames["test"]
    audit = test[["file", "label"]].copy()
    models = {
        "majority": DummyClassifier(strategy="most_frequent").fit(x_train, train["label"]),
        "svm_c1": SVC(C=1, kernel="rbf", gamma="scale").fit(x_train, train["label"]),
        "svm_web": bundle["model"],
    }
    rows = []
    for name, model in models.items():
        audit[name] = model.predict(x_test)
        rows.append({
            "model": name,
            "correct": int((audit[name] == audit["label"]).sum()),
            "test_samples": len(test),
            "accuracy": accuracy_score(audit["label"], audit[name]),
            "macro_f1": f1_score(audit["label"], audit[name], average="macro"),
        })
    reference = pd.read_csv(OUTPUTS_DIR / "test_predictions.csv").set_index("file").sort_index()
    current = audit.set_index("file").sort_index()
    if not (reference.index.equals(current.index) and reference["label"].equals(current["label"])
            and np.array_equal(reference["SVM"], current["svm_web"])):
        raise ValueError("Dự đoán hoặc tập test khác với lần đánh giá SVM đã lưu.")
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUTS_DIR / "baseline_metrics.csv", index=False)
    audit.to_csv(OUTPUTS_DIR / "baseline_predictions.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
