"""
autoresearch-yolo: Fixed evaluation and data harness.

DO NOT MODIFY THIS FILE. The agent only modifies train.py.

This file provides:
- Fixed constants (image size, time budget, etc.)
- Dataset download and preparation
- Dataloader creation
- COCO mAP evaluation
- Results printing
"""

import os
import sys
import json
import time
import subprocess
from pathlib import Path
from copy import deepcopy

import numpy as np
import torch
import yaml
from tqdm import tqdm

# Add project root to path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.general import (
    LOGGER, TQDM_BAR_FORMAT, Profile, check_dataset, check_img_size,
    coco80_to_coco91_class, colorstr, non_max_suppression,
    scale_boxes, xywh2xyxy, xyxy2xywh
)
from utils.metrics import ConfusionMatrix, ap_per_class, box_iou
from utils.dataloaders import create_dataloader
from utils.torch_utils import select_device, smart_inference_mode, de_parallel

# ==============================================================================
# FIXED CONSTANTS — DO NOT MODIFY
# ==============================================================================

IMG_SIZE = 640              # Input image size
TIME_BUDGET = 600           # Training time budget in seconds (10 minutes)
EVAL_BATCH_SIZE = 32        # Batch size for evaluation
NUM_WORKERS = 8             # Dataloader workers
NC = 80                     # Number of COCO classes
DATA_YAML = str(ROOT / "data" / "coco.yaml")  # Dataset config
DATA_DIR = Path.home() / ".cache" / "autoresearch-yolo"  # Dataset cache directory

# COCO class names
COCO_NAMES = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane',
    5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light',
    10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench',
    14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow',
    20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe', 24: 'backpack',
    25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee',
    30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite',
    34: 'baseball bat', 35: 'baseball glove', 36: 'skateboard', 37: 'surfboard',
    38: 'tennis racket', 39: 'bottle', 40: 'wine glass', 41: 'cup', 42: 'fork',
    43: 'knife', 44: 'spoon', 45: 'bowl', 46: 'banana', 47: 'apple',
    48: 'sandwich', 49: 'orange', 50: 'broccoli', 51: 'carrot', 52: 'hot dog',
    53: 'pizza', 54: 'donut', 55: 'cake', 56: 'chair', 57: 'couch',
    58: 'potted plant', 59: 'bed', 60: 'dining table', 61: 'toilet', 62: 'tv',
    63: 'laptop', 64: 'mouse', 65: 'remote', 66: 'keyboard', 67: 'cell phone',
    68: 'microwave', 69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator',
    73: 'book', 74: 'clock', 75: 'vase', 76: 'scissors', 77: 'teddy bear',
    78: 'hair drier', 79: 'toothbrush'
}


# ==============================================================================
# DATASET PREPARATION
# ==============================================================================

def download_dataset():
    """Download COCO 2017 dataset to DATA_DIR if not already present."""
    coco_dir = DATA_DIR / "coco"
    images_dir = coco_dir / "images"
    labels_dir = coco_dir / "labels"

    # Check if already downloaded
    train_images = images_dir / "train2017"
    val_images = images_dir / "val2017"

    if train_images.exists() and val_images.exists() and labels_dir.exists():
        LOGGER.info(f"COCO dataset already exists at {coco_dir}")
        return str(coco_dir)

    LOGGER.info(f"Downloading COCO 2017 dataset to {coco_dir}...")
    coco_dir.mkdir(parents=True, exist_ok=True)

    # Download images
    urls = [
        "http://images.cocodataset.org/zips/train2017.zip",   # 19G, 118k images
        "http://images.cocodataset.org/zips/val2017.zip",      # 1G, 5k images
    ]
    images_dir.mkdir(parents=True, exist_ok=True)

    for url in urls:
        fname = url.split("/")[-1]
        fpath = coco_dir / fname
        if not fpath.exists():
            LOGGER.info(f"Downloading {url}...")
            subprocess.run(["curl", "-L", "-o", str(fpath), url], check=True)
        LOGGER.info(f"Extracting {fname}...")
        subprocess.run(["unzip", "-q", "-o", str(fpath), "-d", str(images_dir)], check=True)

    # Download labels
    labels_url = "https://github.com/WongKinYiu/yolov7/releases/download/v0.1/coco2017labels.zip"
    labels_zip = coco_dir / "coco2017labels.zip"
    if not labels_dir.exists():
        if not labels_zip.exists():
            LOGGER.info(f"Downloading labels...")
            subprocess.run(["curl", "-L", "-o", str(labels_zip), labels_url], check=True)
        LOGGER.info("Extracting labels...")
        subprocess.run(["unzip", "-q", "-o", str(labels_zip), "-d", str(coco_dir)], check=True)
        # The zip extracts to coco/labels/... structure
        extracted = coco_dir / "coco" / "labels"
        if extracted.exists() and not labels_dir.exists():
            extracted.rename(labels_dir)

    LOGGER.info(f"COCO dataset ready at {coco_dir}")
    return str(coco_dir)


def get_data_dict():
    """Load and prepare the data dictionary with correct paths."""
    coco_dir = DATA_DIR / "coco"

    data_dict = {
        'path': str(coco_dir),
        'train': str(coco_dir / 'train2017.txt'),
        'val': str(coco_dir / 'val2017.txt'),
        'nc': NC,
        'names': COCO_NAMES,
    }

    # Create image list files if they don't exist
    for split, img_dir_name in [('train', 'train2017'), ('val', 'val2017')]:
        list_file = coco_dir / f'{img_dir_name}.txt'
        if not list_file.exists():
            img_dir = coco_dir / 'images' / img_dir_name
            if img_dir.exists():
                images = sorted(img_dir.glob('*.jpg'))
                with open(list_file, 'w') as f:
                    f.write('\n'.join(str(p) for p in images))
                LOGGER.info(f"Created {list_file} with {len(images)} images")
        data_dict[split] = str(list_file)

    return data_dict


def create_train_dataloader(data_dict, img_size=IMG_SIZE, batch_size=16, stride=32, hyp=None):
    """Create training dataloader.

    Args:
        data_dict: Data dictionary from get_data_dict()
        img_size: Input image size
        batch_size: Training batch size
        stride: Model stride (usually 32)
        hyp: Hyperparameters dict with augmentation settings

    Returns:
        dataloader, dataset
    """
    default_hyp = {
        'hsv_h': 0.015, 'hsv_s': 0.7, 'hsv_v': 0.4,
        'degrees': 0.0, 'translate': 0.1, 'scale': 0.9,
        'shear': 0.0, 'perspective': 0.0,
        'flipud': 0.0, 'fliplr': 0.5,
        'mosaic': 1.0, 'mixup': 0.15, 'copy_paste': 0.0,
    }
    if hyp:
        default_hyp.update(hyp)

    train_path = data_dict['train']
    dataloader, dataset = create_dataloader(
        train_path,
        img_size,
        batch_size,
        stride,
        single_cls=False,
        hyp=default_hyp,
        augment=True,
        cache=False,
        rect=False,
        rank=-1,
        workers=NUM_WORKERS,
        image_weights=False,
        quad=False,
        prefix=colorstr('train: '),
        shuffle=True,
    )
    return dataloader, dataset


def create_val_dataloader(data_dict, img_size=IMG_SIZE, batch_size=EVAL_BATCH_SIZE, stride=32):
    """Create validation dataloader.

    Args:
        data_dict: Data dictionary from get_data_dict()
        img_size: Input image size
        batch_size: Evaluation batch size
        stride: Model stride (usually 32)

    Returns:
        dataloader
    """
    val_path = data_dict['val']
    dataloader, _ = create_dataloader(
        val_path,
        img_size,
        batch_size,
        stride,
        single_cls=False,
        pad=0.5,
        rect=True,
        workers=NUM_WORKERS,
        prefix=colorstr('val: '),
    )
    return dataloader


# ==============================================================================
# EVALUATION
# ==============================================================================

def process_batch(detections, labels, iouv):
    """Return correct prediction matrix.

    Args:
        detections (array[N, 6]): x1, y1, x2, y2, conf, class
        labels (array[M, 5]): class, x1, y1, x2, y2

    Returns:
        correct (array[N, 10]): for 10 IoU levels
    """
    correct = np.zeros((detections.shape[0], iouv.shape[0])).astype(bool)
    iou = box_iou(labels[:, 1:], detections[:, :4])
    correct_class = labels[:, 0:1] == detections[:, 5]
    for i in range(len(iouv)):
        x = torch.where((iou >= iouv[i]) & correct_class)
        if x[0].shape[0]:
            matches = torch.cat((torch.stack(x, 1), iou[x[0], x[1]][:, None]), 1).cpu().numpy()
            if x[0].shape[0] > 1:
                matches = matches[matches[:, 2].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), i] = True
    return torch.tensor(correct, dtype=torch.bool, device=iouv.device)


@smart_inference_mode()
def evaluate_map(model, dataloader, device, half=True, conf_thres=0.001, iou_thres=0.7, max_det=300):
    """Evaluate model and return mAP metrics.

    Args:
        model: The detection model (must return (predictions, train_outputs) tuple)
        dataloader: Validation dataloader
        device: torch device
        half: Use FP16 inference
        conf_thres: Confidence threshold for NMS
        iou_thres: IoU threshold for NMS
        max_det: Maximum detections per image

    Returns:
        dict with keys: map50_95, map50, precision, recall, num_images
    """
    model = model.to(device)
    half &= device.type == 'cuda'  # FP16 only reliable on CUDA
    model.half() if half else model.float()
    model.eval()

    nc = NC
    iouv = torch.linspace(0.5, 0.95, 10, device=device)
    niou = iouv.numel()

    seen = 0
    names = COCO_NAMES
    class_map = coco80_to_coco91_class()
    s = ('%22s' + '%11s' * 6) % ('Class', 'Images', 'Instances', 'P', 'R', 'mAP50', 'mAP50-95')
    tp, fp, p, r, f1, mp, mr, map50, ap50, map_ = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    dt = Profile(), Profile(), Profile()
    stats = []
    jdict = []

    pbar = tqdm(dataloader, desc=s, bar_format=TQDM_BAR_FORMAT)
    for batch_i, (im, targets, paths, shapes) in enumerate(pbar):
        with dt[0]:
            if device.type != 'cpu':
                im = im.to(device, non_blocking=True)
                targets = targets.to(device)
            im = im.half() if half else im.float()
            im /= 255.0
            nb, _, height, width = im.shape

        # Inference
        with dt[1]:
            preds, _ = model(im)

        # NMS
        targets[:, 2:] *= torch.tensor((width, height, width, height), device=device)
        with dt[2]:
            preds = non_max_suppression(
                preds, conf_thres, iou_thres,
                multi_label=True, agnostic=False, max_det=max_det
            )

        # Metrics
        for si, pred in enumerate(preds):
            labels = targets[targets[:, 0] == si, 1:]
            nl, npr = labels.shape[0], pred.shape[0]
            path, shape = Path(paths[si]), shapes[si][0]
            correct = torch.zeros(npr, niou, dtype=torch.bool, device=device)
            seen += 1

            if npr == 0:
                if nl:
                    stats.append((correct, *torch.zeros((2, 0), device=device), labels[:, 0]))
                continue

            predn = pred.clone()
            scale_boxes(im[si].shape[1:], predn[:, :4], shape, shapes[si][1])

            if nl:
                tbox = xywh2xyxy(labels[:, 1:5])
                scale_boxes(im[si].shape[1:], tbox, shape, shapes[si][1])
                labelsn = torch.cat((labels[:, 0:1], tbox), 1)
                correct = process_batch(predn, labelsn, iouv)
            stats.append((correct, pred[:, 4], pred[:, 5], labels[:, 0]))

            # Save for COCO JSON eval
            image_id = int(path.stem) if path.stem.isnumeric() else path.stem
            box = xyxy2xywh(predn[:, :4])
            box[:, :2] -= box[:, 2:] / 2
            for p_item, b in zip(predn.tolist(), box.tolist()):
                jdict.append({
                    'image_id': image_id,
                    'category_id': class_map[int(p_item[5])],
                    'bbox': [round(x, 3) for x in b],
                    'score': round(p_item[4], 5)
                })

    # Compute metrics
    stats = [torch.cat(x, 0).cpu().numpy() for x in zip(*stats)]
    if len(stats) and stats[0].any():
        tp, fp, p, r, f1, ap, ap_class = ap_per_class(*stats, plot=False, names=names)
        ap50, ap = ap[:, 0], ap.mean(1)
        mp, mr, map50, map_ = p.mean(), r.mean(), ap50.mean(), ap.mean()
    nt = np.bincount(stats[3].astype(int), minlength=nc)

    # Print summary
    pf = '%22s' + '%11i' * 2 + '%11.3g' * 4
    LOGGER.info(pf % ('all', seen, nt.sum(), mp, mr, map50, map_))

    # Try pycocotools evaluation for official COCO mAP
    coco_map, coco_map50 = map_, map50
    if len(jdict):
        try:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval

            data_dict = get_data_dict()
            anno_json = str(Path(data_dict['path']) / 'annotations' / 'instances_val2017.json')
            if Path(anno_json).exists():
                pred_json = str(ROOT / 'predictions.json')
                with open(pred_json, 'w') as f:
                    json.dump(jdict, f)

                anno = COCO(anno_json)
                pred = anno.loadRes(pred_json)
                eval_ = COCOeval(anno, pred, 'bbox')
                eval_.params.imgIds = [int(Path(x).stem) for x in dataloader.dataset.im_files]
                eval_.evaluate()
                eval_.accumulate()
                eval_.summarize()
                coco_map, coco_map50 = eval_.stats[:2]

                # Clean up
                os.remove(pred_json)
        except Exception as e:
            LOGGER.info(f'pycocotools mAP evaluation failed: {e}')

    # Restore model to training mode
    model.float()
    model.train()

    return {
        'map50_95': float(coco_map),
        'map50': float(coco_map50),
        'precision': float(mp),
        'recall': float(mr),
        'num_images': seen,
    }


# ==============================================================================
# RESULTS PRINTING
# ==============================================================================

def print_results(results, training_seconds, total_seconds, peak_vram_mb, num_epochs, num_params_M, img_size=IMG_SIZE):
    """Print results in autoresearch format for easy parsing.

    Args:
        results: dict from evaluate_map()
        training_seconds: Wall clock training time
        total_seconds: Total time including eval
        peak_vram_mb: Peak VRAM usage in MB
        num_epochs: Number of epochs completed (can be fractional)
        num_params_M: Number of model parameters in millions
        img_size: Image size used
    """
    print("\n---")
    print(f"val_map50_95:     {results['map50_95']:.6f}")
    print(f"val_map50:        {results['map50']:.6f}")
    print(f"precision:        {results['precision']:.6f}")
    print(f"recall:           {results['recall']:.6f}")
    print(f"training_seconds: {training_seconds:.1f}")
    print(f"total_seconds:    {total_seconds:.1f}")
    print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
    print(f"num_epochs:       {num_epochs:.1f}")
    print(f"num_params_M:     {num_params_M:.1f}")
    print(f"img_size:         {img_size}")


# ==============================================================================
# UTILITIES
# ==============================================================================

def count_parameters(model):
    """Count model parameters in millions."""
    return sum(p.numel() for p in model.parameters()) / 1e6


def get_peak_vram_mb():
    """Get peak GPU VRAM usage in MB."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024 / 1024
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.mps.current_allocated_memory() / 1024 / 1024  # approximate
    return 0.0


def reset_vram_tracking():
    """Reset peak VRAM tracking."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        torch.mps.empty_cache()


# ==============================================================================
# MAIN — Run this to download and verify the dataset
# ==============================================================================

if __name__ == "__main__":
    print("autoresearch-yolo: Data preparation")
    print("=" * 50)

    # Download dataset
    coco_dir = download_dataset()
    print(f"\nDataset directory: {coco_dir}")

    # Verify
    data_dict = get_data_dict()
    print(f"Train images list: {data_dict['train']}")
    print(f"Val images list: {data_dict['val']}")
    print(f"Number of classes: {data_dict['nc']}")

    # Quick test: create val dataloader
    print("\nTesting val dataloader...")
    val_loader = create_val_dataloader(data_dict, batch_size=4)
    batch = next(iter(val_loader))
    print(f"Val batch shape: {batch[0].shape}")
    print(f"\nData preparation complete!")
