# demo.py — Real-time webcam demo using the full pipeline (Variant E).
#
# Usage:
#   python demo.py --variant E       # use any trained variant A-E
#   python demo.py --variant C --cam 1
#
# Controls:
#   Q / Esc  — quit
#   S        — save a screenshot

import argparse
import time
import cv2
import numpy as np
import pickle
import os

import config
import pipeline as pl
import processing as proc


def load_model_for_demo(variant, model_dir=config.MODEL_DIR):
    path = os.path.join(model_dir, f"variant_{variant.name}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No trained model found at {path}. "
            f"Run main.py first to train the models."
        )
    with open(path, "rb") as f:
        art = pickle.load(f)
    if art["pca"] is not None:
        variant.attach_pca(art["pca"])
    return art["clf"]


def run_demo(variant_name="E (Full)", cam_index=0):
    # Select variant
    variant_map = {v.name: v for v in pl.ALL_VARIANTS}
    if variant_name not in variant_map:
        print(f"Unknown variant '{variant_name}'. "
              f"Choose from: {list(variant_map)}")
        return
    variant = variant_map[variant_name]

    # Load model
    print(f"Loading model for Variant {variant.name} ...")
    clf = load_model_for_demo(variant)

    # Label map — rebuild from the model (sklearn stores class labels)
    class_labels = clf.classes_

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"Cannot open camera index {cam_index}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    tl = config.ROI_TOP_LEFT
    br = config.ROI_BOTTOM_RIGHT

    # FPS tracking
    fps_buffer = []
    prediction = "---"
    confidence = 0.0

    print("Press Q or Esc to quit, S to save screenshot.")

    while True:
        t_frame = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ── Crop the ROI ────────────────────────────────────────────────────
        roi = frame_rgb[tl[1]:br[1], tl[0]:br[0]]
        roi = cv2.resize(roi, config.IMAGE_SIZE)

        # ── Pipeline inference ──────────────────────────────────────────────
        t0      = time.perf_counter()
        feat    = variant.extract(roi)
        feat    = variant.apply_pca(feat.reshape(1, -1))[0]
        y_pred  = clf.predict(feat.reshape(1, -1))[0]
        infer_ms = (time.perf_counter() - t0) * 1000

        prediction = str(class_labels[y_pred]) if y_pred < len(class_labels) else str(y_pred)

        # ── Draw overlays ───────────────────────────────────────────────────
        disp = frame.copy()

        # ROI rectangle
        cv2.rectangle(disp, tl, br, (0, 255, 0), 2)

        # Prediction label
        cv2.putText(disp, f"Sign: {prediction}",
                    (tl[0], tl[1] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        # FPS
        elapsed = time.perf_counter() - t_frame
        fps_buffer.append(1.0 / max(elapsed, 1e-6))
        if len(fps_buffer) > 30:
            fps_buffer.pop(0)
        mean_fps = np.mean(fps_buffer)

        cv2.putText(disp,
                    f"FPS: {mean_fps:.1f}  Infer: {infer_ms:.1f}ms  "
                    f"Variant: {variant.name}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

        # Instructions
        cv2.putText(disp, "Place hand in green box | Q=quit | S=save",
                    (10, disp.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow(f"ASL Pipeline — Variant {variant.name}", disp)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            fname = f"screenshot_{int(time.time())}.png"
            cv2.imwrite(fname, disp)
            print(f"Screenshot saved: {fname}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ASL sign language demo")
    parser.add_argument("--variant", type=str, default="E (Full)",
                        help="Pipeline variant name (A, B, C, D, E (Full))")
    parser.add_argument("--cam", type=int, default=0,
                        help="Camera index")
    args = parser.parse_args()
    run_demo(args.variant, args.cam)
