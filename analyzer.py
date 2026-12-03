"""Artist classification: TF-IDF, FRIDA and the primary TF-IDF + FRIDA model."""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from dataset import fingerprint, grouped_cv, load_fragments, split_dataset
from embeddings import TextEncoder, EncoderConfig, cached_embeddings, prepare_texts
from metrics_report import write_metrics


METHODS = ("tfidf", "embeddings", "hybrid")
MAIN_METHOD = "hybrid"
MODEL_DIR = Path("data/models")
CONFIGS = {
    "tfidf": {"C": 10.0, "tol": 1e-4, "alpha": 0.0},
    "embeddings": {"C": 10.0, "tol": 1e-6, "alpha": 1.0},
    "hybrid": {"C": 100.0, "tol": 1e-6, "alpha": 1.0},
}


def build_tfidf():
    return TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1,
                           max_features=100_000, sublinear_tf=True)


def combine_features(tfidf, vectors, alpha=1.0):
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha должен быть неотрицательным конечным числом.")
    if alpha == 0:
        return sparse.csr_matrix(tfidf, dtype=np.float64)
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[0] != tfidf.shape[0]:
        raise ValueError("Нужен один embedding на каждую строку TF-IDF.")
    return sparse.hstack((tfidf, sparse.csr_matrix(alpha * vectors)), format="csr", dtype=np.float64)


def _features(method, tfidf, vectors):
    if method == "tfidf":
        return tfidf
    if method == "embeddings":
        return np.asarray(vectors, dtype=np.float64)
    return combine_features(tfidf, vectors, CONFIGS["hybrid"]["alpha"])


def _classifier(method, random_state):
    config = CONFIGS[method]
    return LogisticRegression(C=config["C"], tol=config["tol"], class_weight="balanced",
                              max_iter=2000, random_state=random_state)


def predict_probabilities(bundle, texts, vectors=None):
    if bundle.get("format") not in ("artist_analyzer_v1", "artist_analyzer_v2") or bundle.get("method") not in METHODS:
        raise ValueError("Ожидалась модель, сохранённая analyzer.py.")
    texts = prepare_texts(texts)
    method = bundle["method"]
    if method != "tfidf":
        if vectors is None or len(vectors) != len(texts):
            raise ValueError("Нужен один embedding на каждый текст.")
        vectors = np.asarray(vectors, dtype=np.float64)
    tfidf = bundle["vectorizer"].transform(texts) if method != "embeddings" else None
    if method == "hybrid":
        features = combine_features(tfidf, vectors, bundle["params"]["alpha"])
    elif method == "tfidf":
        features = tfidf
    else:
        features = vectors
    return bundle["classifier"].predict_proba(features)


def predict_fragments(bundle, texts, encoder=None, device="auto", local_files_only=True):
    if bundle.get("format") not in ("artist_analyzer_v1", "artist_analyzer_v2") or bundle.get("method") not in METHODS:
        raise ValueError("Ожидалась модель, сохранённая analyzer.py.")
    texts = prepare_texts(texts)
    vectors = None
    if bundle["method"] != "tfidf":
        config = EncoderConfig(**bundle["encoder"])
        encoder = encoder or TextEncoder(config, device=device, local_files_only=local_files_only)
        if encoder.config != config:
            raise ValueError("Encoder не совпадает с моделью, использованной при обучении.")
        vectors, _ = encoder.encode(texts, progress=False)
    probabilities = predict_probabilities(bundle, texts, vectors)
    classes = bundle["classifier"].classes_.tolist()
    return [{"artist": str(classes[row.argmax()]),
             "probabilities": dict(zip(classes, map(float, row)))} for row in probabilities]


def load_model(method=MAIN_METHOD, model_dir=MODEL_DIR):
    if method not in METHODS:
        raise ValueError(f"Выберите один из вариантов: {', '.join(METHODS)}.")
    path = Path(model_dir) / method / "model.joblib"
    if not path.exists():
        raise ValueError("Модель не найдена. Выполните python analyzer.py train.")
    return joblib.load(path)


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def train_classifier(data_dir=Path("data/processed"), model_dir=MODEL_DIR,
                     cache_dir=Path("data/embedding_cache"), report_dir=Path("reports"),
                     pdf_path=Path("output/pdf/metrics.pdf"), device="auto", batch_size=8,
                     local_files_only=True, random_state=42, encoder=None, write_pdf=True):
    """Reproduce three fixed models; the user-selected primary model is hybrid.

    All fits use train only. CV evaluates the already fixed settings and does
    not change the chosen family or hyperparameters based on another test run.
    """
    fragments = load_fragments(data_dir)
    train, test, groups = split_dataset(fragments, 0.2, random_state)
    texts = np.array(prepare_texts([f.text for f in fragments]), dtype=object)
    labels = np.array([f.artist for f in fragments])
    artists = np.unique(labels).tolist()
    encoder = encoder or TextEncoder(device=device, local_files_only=local_files_only)
    vectors, encoding = cached_embeddings(texts, encoder, cache_dir, batch_size)
    scores = {method: [] for method in METHODS}
    cv = grouped_cv(labels[train], groups[train], random_state)
    print(f"Train: {len(train)}, test: {len(test)}. Основная модель: TF-IDF + {encoder.config.model_name}.", flush=True)
    with threadpool_limits(limits=2):
        for fold, (fit, valid) in enumerate(cv):
            vectorizer = build_tfidf()
            fit_tfidf = vectorizer.fit_transform(texts[train][fit])
            valid_tfidf = vectorizer.transform(texts[train][valid])
            for method in METHODS:
                classifier = _classifier(method, random_state).fit(
                    _features(method, fit_tfidf, vectors[train][fit]), labels[train][fit])
                predictions = classifier.predict(_features(method, valid_tfidf, vectors[train][valid]))
                scores[method].append(float(f1_score(labels[train][valid], predictions, average="macro")))
            print(f"CV {fold+1}/{len(cv)}", flush=True)
        vectorizer = build_tfidf()
        train_tfidf = vectorizer.fit_transform(texts[train])
        test_tfidf = vectorizer.transform(texts[test])
        bundles, results, all_predictions = {}, {}, {}
        for method in METHODS:
            classifier = _classifier(method, random_state).fit(
                _features(method, train_tfidf, vectors[train]), labels[train])
            probabilities = classifier.predict_proba(_features(method, test_tfidf, vectors[test]))
            predictions = classifier.classes_[probabilities.argmax(axis=1)]
            results[method] = {
                "params": dict(CONFIGS[method]), "cv_macro_f1": float(np.mean(scores[method])),
                "cv_std": float(np.std(scores[method])), "cv_fold_macro_f1": scores[method],
                "test_accuracy": float(accuracy_score(labels[test], predictions)),
                "test_macro_f1": float(f1_score(labels[test], predictions, average="macro")),
                "classification_report": classification_report(labels[test], predictions,
                    labels=artists, output_dict=True, zero_division=0),
                "confusion_matrix": confusion_matrix(labels[test], predictions, labels=artists).tolist(),
                "correct": int(np.sum(predictions == labels[test])),
                "errors": int(np.sum(predictions != labels[test])),
            }
            bundles[method] = {"format": "artist_analyzer_v2", "method": method,
                               "params": dict(CONFIGS[method]), "classifier": classifier,
                               "vectorizer": vectorizer if method != "embeddings" else None,
                               "encoder": asdict(encoder.config),
                               "lines_per_fragment": 8, "min_lines": 4}
            all_predictions[method] = probabilities

    train_set = set(train.tolist())
    manifest = [{"artist": f.artist, "title": f.title, "song": f.song, "group": str(groups[i]),
                 "split": "train" if i in train_set else "test"} for i, f in enumerate(fragments)]
    dataset_hash = hashlib.sha256(json.dumps(
        [[asdict(f), row["group"], row["split"]] for f, row in zip(fragments, manifest)],
        ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    report = {
        "main_method": MAIN_METHOD, "selection": "fixed_after_previous_experiments_by_user_request",
        "artists": artists, "results": results, "dataset_hash": dataset_hash,
        "random_state": random_state, "test_size": 0.2, "cv_folds": len(cv),
        "lines_per_fragment": 8, "min_lines": 4, "splits": {},
        "encoder": asdict(encoder.config), "encoding": encoding,
        "package_versions": {name: version(name) for name in
                             ("torch", "transformers", "scikit-learn", "numpy", "scipy")},
    }
    for name, indices in (("train", train), ("test", test)):
        report["splits"][name] = {
            "fragments": len(indices), "songs": len({fragments[i].song for i in indices}),
            "groups": len(set(groups[indices])),
            "fragments_per_artist": dict(Counter(labels[indices].tolist())),
        }
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    for method, bundle in bundles.items():
        bundle["dataset_hash"] = dataset_hash
        folder = model_dir / method
        folder.mkdir(exist_ok=True)
        joblib.dump(bundle, folder / "model.joblib")
    _write_json(model_dir / "split_manifest.json", manifest)
    _write_json(model_dir / "test_predictions.json", [
        {"artist": fragments[i].artist, "title": fragments[i].title, "song": fragments[i].song,
         "fragment": fingerprint(fragments[i].text), "predictions": {
            method: {"artist": artists[prob[row].argmax()],
                     "probabilities": dict(zip(artists, map(float, prob[row])))}
            for method, prob in all_predictions.items()}}
        for row, i in enumerate(test)])
    write_metrics(report, report_dir=report_dir, pdf_path=pdf_path, write_pdf=write_pdf)
    for method, result in results.items():
        print(f"{method}: CV F1={result['cv_macro_f1']:.4f}; test F1={result['test_macro_f1']:.4f}; "
              f"accuracy={result['test_accuracy']:.2%}", flush=True)
    return bundles, report


def main():
    parser = argparse.ArgumentParser(description="Основной классификатор исполнителя: TF-IDF + FRIDA")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Обучить три фиксированных варианта и обновить отчёт")
    train.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    train.add_argument("--cache-dir", type=Path, default=Path("data/embedding_cache"))
    train.add_argument("--batch-size", type=int, default=8)
    predict = commands.add_parser("predict", help="Определить исполнителя; по умолчанию используется объединение")
    predict.add_argument("--method", choices=METHODS, default=MAIN_METHOD)
    source = predict.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--file", type=Path)
    for command in (train, predict):
        command.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
        command.add_argument("--download", action="store_true", help="Разрешить скачать указанную версию encoder-модели")
        command.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    try:
        if args.command == "train":
            train_classifier(data_dir=args.data_dir, model_dir=args.model_dir,
                             cache_dir=args.cache_dir, device=args.device, batch_size=args.batch_size,
                             local_files_only=not args.download)
        else:
            text = args.file.read_text(encoding="utf-8") if args.file else args.text
            result = predict_fragments(load_model(args.method, args.model_dir), text,
                                       device=args.device, local_files_only=not args.download)
            print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, OSError) as error:
        parser.exit(1, f"Ошибка анализатора: {error}\n")


if __name__ == "__main__":
    main()
