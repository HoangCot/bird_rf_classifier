"""Chạy toàn bộ thực nghiệm của Đăng.

    python scripts/run_experiments.py --quick   # chạy thử (10 loài, vài phút)
    python scripts/run_experiments.py           # chạy thật
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from src import compare_models as cm
from src import evaluate as ev
from src.feature_selection import build_ig_selector, build_scaler, load_feature_arrays
from src.train import prepare_cv_folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--features-dir", type=Path, default=ROOT / "data" / "features")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    args = ap.parse_args()

    data = load_feature_arrays(features_dir=args.features_dir)
    if "X_test" not in data:
        sys.exit("Thiếu X_test.npy / y_test.npy trong thư mục đặc trưng.")
    X_tr, y_tr, X_te, y_te = (data[k] for k in ("X_train", "y_train", "X_test", "y_test"))

    summary = json.loads((args.models_dir / "rf_train_summary.json").read_text(encoding="utf-8"))
    rf_params, ig_k = summary["best_rf_params"], summary["best_feature_config"]["ig_k"]
    label_map = json.loads((args.models_dir / "label_map.json").read_text(encoding="utf-8"))
    names = [label_map[str(i)] for i in range(len(label_map))]

    dt_grid, knn_grid, n_splits, pca_dim = cm.DT_GRID, cm.KNN_GRID, 5, 300
    reports, out_json = args.reports_dir, args.models_dir / "model_metrics.json"
    if args.quick:  # chỉ để kiểm tra code chạy được, KHÔNG dùng số liệu này
        tr, te = y_tr < 10, y_te < 10
        X_tr, y_tr, X_te, y_te, names = X_tr[tr], y_tr[tr], X_te[te], y_te[te], names[:10]
        rf_params = {**rf_params, "n_estimators": 30}
        dt_grid, knn_grid, n_splits, pca_dim = dt_grid[:1], knn_grid[:2], 3, 50
        reports = args.reports_dir / "quick"
        out_json = reports / "model_metrics.json"
    figs, tables = reports / "figures", reports / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    # Scaler + IG fit trên toàn bộ Train. Dùng lại file của Sáng nếu có.
    saved = not args.quick and (args.models_dir / "scaler.joblib").is_file()
    if saved:
        scaler = joblib.load(args.models_dir / "scaler.joblib")
        selector = joblib.load(args.models_dir / "selector_pca.joblib")
        Z_tr = scaler.transform(X_tr).astype(np.float32)
    else:
        scaler = build_scaler()
        Z_tr = scaler.fit_transform(X_tr).astype(np.float32)
        selector = build_ig_selector(ig_k=ig_k, n_features=Z_tr.shape[1], n_jobs=-1).fit(Z_tr, y_tr)
    Z_te = scaler.transform(X_te).astype(np.float32)
    selected = selector.get_support(indices=True)
    ig_scores = selector.scores_
    ig_k = len(selected)

    print("[1/4] So sánh mô hình (CV trên Train, rồi đo trên Test)", flush=True)
    folds = prepare_cv_folds(X_tr, y_tr, n_splits=n_splits)
    rows, main_rf = [], None
    variant_label = {"all": "Tất cả 2316", "ig": f"IG {ig_k}", "pca": f"PCA {pca_dim}"}
    real = args.models_dir / "rf_model.joblib"
    # File Git LFS chưa tải chỉ nặng ~134 byte
    has_real = not args.quick and real.is_file() and real.stat().st_size > 1_000_000
    # Chạy tiếp: bỏ qua các dòng đã xong ở lần chạy trước
    done_file = tables / "model_comparison.csv"
    if not args.quick and done_file.is_file():
        rows = pd.read_csv(done_file, encoding="utf-8-sig").to_dict(orient="records")
        print(f"Đã có {len(rows)} dòng kết quả, chạy tiếp phần còn lại.", flush=True)
    done = {(r["mo_hinh"], r["dac_trung"]) for r in rows}
    for name, grid in [("RandomForest", [rf_params]), ("DecisionTree", dt_grid), ("kNN", knn_grid)]:
        for variant in ("all", "ig", "pca"):
            if (name, variant_label[variant]) in done:
                print(f"    Bỏ qua {name} [{variant}] (đã có)", flush=True)
                continue
            params, cv = cm.cross_validate(name, grid, variant, folds, ig_k, pca_dim)
            Xa, Xb = cm.make_variant(variant, Z_tr, Z_te, ig_scores, ig_k, pca_dim)
            model = cm.build_model(name, params)
            test = cm.evaluate(model, Xa, y_tr, Xb, y_te)
            # Chỉ giữ RF trong RAM khi không có file mô hình thật để dùng lại
            if name == "RandomForest" and variant == "ig" and not has_real:
                main_rf = model  # mô hình chính để phân tích lỗi
            rows.append({"mo_hinh": name, "dac_trung": variant_label[variant],
                         "tham_so": json.dumps(params),
                         "cv_top1": cv["top1_acc"], "cv_top3": cv["top3_acc"],
                         "cv_macro_f1": cv["macro_f1"], "test_top1": test["top1_acc"],
                         "test_top3": test["top3_acc"], "test_macro_f1": test["macro_f1"]})
            pd.DataFrame(rows).to_csv(tables / "model_comparison.csv", index=False,
                                      encoding="utf-8-sig")  # lưu dần, lỡ dừng vẫn còn
            del model, Xa, Xb
            gc.collect()  # giải phóng RAM trước khi huấn luyện tiếp
    comp = pd.DataFrame(rows)
    comp["ten"] = comp["mo_hinh"] + " | " + comp["dac_trung"]
    ev.plot_bars(comp, "ten", figs / "model_comparison.png", "So sánh mô hình")

    print("[2/4] Ablation study", flush=True)
    abl = pd.DataFrame(cm.ablation(Z_tr, y_tr, Z_te, y_te, rf_params))
    abl.to_csv(tables / "ablation.csv", index=False, encoding="utf-8-sig")
    ev.plot_bars(abl, "nhom", figs / "ablation.png", "Ablation theo nhóm đặc trưng (Random Forest)")

    print("[3/4] Phân tích lỗi của mô hình chính", flush=True)
    if has_real:
        main_rf = joblib.load(real)
    elif main_rf is None:  # dòng RF + IG đã bị bỏ qua khi chạy tiếp
        main_rf = cm.build_model("RandomForest", rf_params).fit(Z_tr[:, selected], y_tr)
    y_pred, proba = ev.predict_with_proba(main_rf, Z_te[:, selected])
    metrics = cm.compute_classification_metrics(y_te, y_pred, proba, main_rf.classes_)
    pairs = ev.confused_pairs(y_te, y_pred, names)
    pairs.to_csv(tables / "confused_pairs.csv", index=False, encoding="utf-8-sig")
    ev.per_class_f1(y_te, y_pred, names).to_csv(tables / "per_class_f1.csv", index=False,
                                                encoding="utf-8-sig")
    ev.plot_confusion_matrix(y_te, y_pred, len(names), figs / "confusion_matrix.png")
    imp = ev.feature_importance(main_rf, selected, figs / "feature_importance.png")
    imp.to_csv(tables / "feature_importance.csv", index=False, encoding="utf-8-sig")
    same_group = ev.same_group_error_rate(y_te, y_pred, names)

    print("[4/4] Xuất model_metrics.json", flush=True)
    out_json.write_text(json.dumps({
        "main_model": "RandomForest + IG",
        "n_train": int(len(y_tr)), "n_test": int(len(y_te)), "n_classes": len(names),
        **metrics,
        "same_group_error_rate": same_group,
        "models": comp.drop(columns="ten").to_dict(orient="records"),
        "ablation": abl.to_dict(orient="records"),
        "top_confused_pairs": pairs.head(10).to_dict(orient="records"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Xong. Kết quả trong {reports} và {out_json}")


if __name__ == "__main__":
    main()
