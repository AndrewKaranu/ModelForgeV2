"""Standalone CPU-only Classical ML baseline trainer & evaluator (`runtimes/tabular-ml/runner.py`).

Trains a scikit-learn / LightGBM / XGBoost pipeline on JSONL train rows, evaluates strictly
on held-out test rows, saves `pipeline.joblib`, and writes predictions + latency to `output.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 4:
        print("Usage: runner.py <preset> <input_json> <model_joblib> <output_json>", file=sys.stderr)
        return 2
    preset, inp_path, model_path, out_path = args[0], Path(args[1]), Path(args[2]), Path(args[3])
    payload = json.loads(inp_path.read_text(encoding="utf-8"))
    x_train: list[str] = payload["x_train"]
    y_train: list[str] = payload["y_train"]
    x_test: list[str] = payload["x_test"]

    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import LabelEncoder
    from sklearn.svm import LinearSVC

    t0 = time.perf_counter()
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True)
    if preset == "tfidf_linearsvc":
        clf = LinearSVC(class_weight="balanced", random_state=42)
        pipe = Pipeline([("tfidf", vec), ("clf", clf)])
        pipe.fit(x_train, y_train)
        preds = [str(p) for p in pipe.predict(x_test)]
        joblib.dump(pipe, model_path)
    elif preset == "tfidf_gbm":
        le = LabelEncoder()
        y_enc = le.fit_transform(y_train)
        try:
            from lightgbm import LGBMClassifier
            estimator = LGBMClassifier(n_estimators=100, learning_rate=0.1, random_state=42, verbose=-1)
        except Exception:
            from sklearn.ensemble import HistGradientBoostingClassifier
            estimator = HistGradientBoostingClassifier(max_iter=100, random_state=42)
        x_tr = vec.fit_transform(x_train).toarray()
        x_te = vec.transform(x_test).toarray()
        estimator.fit(x_tr, y_enc)
        preds = [str(lbl) for lbl in le.inverse_transform(estimator.predict(x_te))]
        joblib.dump({"vectorizer": vec, "label_encoder": le, "estimator": estimator}, model_path)
    else:
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
        pipe = Pipeline([("tfidf", vec), ("clf", clf)])
        pipe.fit(x_train, y_train)
        preds = [str(p) for p in pipe.predict(x_test)]
        joblib.dump(pipe, model_path)

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    out_path.write_text(json.dumps({"predictions": preds, "duration_ms": elapsed_ms, "backend": "sklearn"}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
