# txt_detect_Yv12_keras_ocr.py
"""
Script to:
1. Run YOLOv12 on images (text region detection).
2. Generate crops of the detected regions.
3. Recognise the text in the crops using keras-ocr (standalone Recognizer).
4. Return a DataFrame with the results (osmId, image_id, recognised text, path_crop).
"""

import os
import cv2
import torch
import gc
import keras_ocr
import pandas as pd
from tqdm import tqdm
import tensorflow as tf
from ultralytics import YOLO

# Configure dynamic GPU memory growth for TensorFlow
gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# ======================
# --- OCR initialisation
# ======================
def init_recognizer():
    """Initialises the keras-ocr Recognizer (without detector)."""
    recognizer = keras_ocr.recognition.Recognizer()
    recognizer.compile()
    return recognizer

# ======================
# --- YOLOv12 prediction + CROP
# ======================

def yolo_predict_and_crop(
    weights, source_dir, output_dir,
    img_size=640, conf_thres=0.25, iou_thres=0.45,
    device=None, workers=4
):
    """
    - Runs YOLOv12 inference on the images in source_dir.
    - Saves crops to output_dir (preserving the folder hierarchy).
    - Returns a DataFrame with metadata and saves a log of images without detections.
    """

    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Load YOLO model
    model = YOLO(weights)
    model.to(device)

    results_data = []
    no_detections = []

    # Iterate over images
    for root, _, files in os.walk(source_dir):
        rel_dir = os.path.relpath(root, source_dir)
        parts = rel_dir.split(os.sep)

        # Display only "class/tag_value"
        if len(parts) >= 2:
            short_desc = f"{parts[0]}\\{parts[1]}"
        else:
            short_desc = rel_dir  # fallback for the root

        # List images only
        image_files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        if not image_files:
            continue  # <-- skip directories without images

        for fname in tqdm(image_files, desc=f"Processing {short_desc}", unit="img"):
            img_path = os.path.join(root, fname)
            image_id = os.path.splitext(fname)[0]

            # YOLO inference
            preds = model.predict(
                source=img_path,
                imgsz=img_size,
                conf=conf_thres,
                iou=iou_thres,
                device=device,
                workers=workers,
                save=False,
                verbose=False
            )

            boxes = preds[0].boxes.xyxy.cpu().numpy()
            if len(boxes) == 0:
                # No detection
                rel_dir = os.path.relpath(root, source_dir)
                parts = rel_dir.split(os.sep)
                osm_id_fmt = parts[-1] if parts else None
                no_detections.append({
                    "osmId_formatado": osm_id_fmt,
                    "image_id": image_id,
                    "path": img_path
                })
                continue

            # Save crops
            for det_idx, det in enumerate(boxes):
                x1, y1, x2, y2 = map(int, det[:4])
                crop = cv2.imread(img_path)[y1:y2, x1:x2]

                if crop is None or crop.size == 0:
                    continue

                # Build the path preserving the hierarchy
                rel_dir = os.path.relpath(root, source_dir)
                crop_dir = os.path.join(output_dir, rel_dir)
                os.makedirs(crop_dir, exist_ok=True)

                crop_name = f"{image_id}_crop{det_idx}.jpg"
                crop_path = os.path.join(crop_dir, crop_name)
                cv2.imwrite(crop_path, crop)

                # Extract attributes
                parts = rel_dir.split(os.sep)
                osm_id_fmt = parts[-1] if parts else None
                edgv_class = parts[0] if len(parts) > 0 else None
                tag_value = parts[1] if len(parts) > 1 else None

                results_data.append({
                    "osmId_formatado": osm_id_fmt,
                    "classe": edgv_class,
                    "tag_value": tag_value,
                    "image_id": image_id,
                    "path_crop": crop_path
                })

    # Save log of non-detections
    log_no_det = os.path.join(output_dir, "no_detections.csv")
    pd.DataFrame(no_detections).to_csv(log_no_det, index=False)
    print(f"[INFO] Log of images without detections saved to {log_no_det}")

    return pd.DataFrame(results_data)

# ======================
# --- Name recognition with KERAS-OCR
# ======================

# --- Image pre-processing for OCR ---
# Not used: results were worse when applied
def preprocess_crop(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    # If too small, upscale the resolution
    if gray.shape[0] < 32 or gray.shape[1] < 128:
        gray = cv2.resize(gray, (max(128, gray.shape[1]*2), max(32, gray.shape[0]*2)))
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)  # keras-ocr expects 3 channels

def run_ocr_on_crops(df_crops, recognizer):
    """
    Runs OCR on the crops listed in the DataFrame returned by YOLO.
    Returns a DataFrame with extra columns:
      - words_sli: list of detected words
      - texto_sli: string with the words separated by spaces
    """
    results = []

    for path_crop in tqdm(df_crops["path_crop"], desc="OCR on crops", unit="img"):
        try:
            img = keras_ocr.tools.read(path_crop)
            preds = recognizer.recognize(img)   # <- a single image
            words = preds if preds else []
            text  = " ".join(words) if words else ""
        except Exception as e:
            words, text = [], f"[OCR_ERROR:{e}]"

        row = df_crops[df_crops["path_crop"] == path_crop].iloc[0].to_dict()
        row.update({
            "words_sli": words,
            "texto_sli": text
        })
        results.append(row)

        # Free memory
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df_out = pd.DataFrame(results)

    # reorder columns
    preferred = ["osmId_formatado", "classe", "tag_value", "image_id", "words_sli", "texto_sli"]
    others = [c for c in df_out.columns if c not in preferred + ["path_crop"]]
    col_order = preferred + others + ["path_crop"]
    df_out = df_out[col_order]

    return df_out

# ---
def run_ocr_on_crops1(df_crops, recognizer):
    """
    Runs OCR on the crops listed in the DataFrame returned by YOLO.
    Returns a DataFrame with the extra column 'texto_sli'.
    """
    texts = []
    for path_crop in tqdm(df_crops["path_crop"], desc="OCR on crops"):
        try:
            img = keras_ocr.tools.read(path_crop)
            preds = recognizer.recognize(img)
            text = " ".join(preds) if preds else ""
        except Exception as e:
            text = f"[OCR_ERROR:{e}]"
        texts.append(text)

    df_crops = df_crops.copy()
    df_crops["texto_sli"] = texts
    return df_crops

def run_ocr_on_crops2(df_crops, recognizer):
    """
    Runs OCR on the crops listed in the DataFrame returned by YOLO.
    Returns a DataFrame with extra columns:
      - words_sli: list of detected words
      - texto_sli: joined text (same content as words_sli, to ease later comparisons)
    """
    all_words = []
    all_texts = []

    for path_crop in tqdm(df_crops["path_crop"], desc="OCR on crops", unit="img"):
        try:
            img = keras_ocr.tools.read(path_crop)
            preds = recognizer.recognize(img)  # list of strings
            words = preds if preds else []
            text  = " ".join(words) if words else ""
        except Exception as e:
            words, text = [], [f"[OCR_ERROR:{e}]"]

        all_words.append(words)
        all_texts.append(text)

    df_out = df_crops.copy()
    df_out["words_sli"] = all_words
    df_out["texto_sli"] = all_texts

    # reorder columns
    preferred = ["osmId_formatado", "classe", "tag_value", "image_id", "words_sli", "texto_sli"]
    others = [c for c in df_out.columns if c not in preferred + ["path_crop"]]
    col_order = preferred + others + ["path_crop"]
    df_out = df_out[col_order]

    return df_out

# ======================
# --- Rebuild df_crops
# ======================

def rebuild_df_crops(output_dir):
    """
    Rebuilds df_crops by reading the crops already saved to disk.
    Returns a DataFrame in the same format as yolo_predict_and_crop.
    """
    data = []
    for root, _, files in os.walk(output_dir):
        for fname in files:
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                path_crop = os.path.join(root, fname)
                image_id = fname.split("_crop")[0]  # recover the original id
                rel_dir = os.path.relpath(root, output_dir)
                parts = rel_dir.split(os.sep)
                osm_id_fmt = parts[-1] if len(parts) > 0 else None
                edgv_class = parts[0] if len(parts) > 0 else None
                tag_value = parts[1] if len(parts) > 1 else None

                data.append({
                    "osmId_formatado": osm_id_fmt,
                    "classe": edgv_class,
                    "tag_value": tag_value,
                    "image_id": image_id,
                    "path_crop": path_crop
                })

    df_crops = pd.DataFrame(data)
    return df_crops