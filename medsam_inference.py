#!/usr/bin/env python3
"""
MedSAM Inference Script — OCT Layer Segmentation (Layers 1, 2, 3)
==================================================================
Runs inference with a fine-tuned MedSAM model on OCT B-scans and
outputs binary segmentation masks + optional overlay visualizations.

Usage:
  bash run_inference.sh        (recommended)

  python medsam_inference.py --input /path/to/image.png
  python medsam_inference.py --input /path/to/image_dir/
  python medsam_inference.py --input_csv data.csv --image_col file_path_coris
"""

import os
import argparse
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
from transformers import SamModel, SamProcessor


# ============================================================
# CONSTANTS — do not change
# ============================================================
MEDSAM_MODEL      = 'wanglab/medsam-vit-base'
MEDSAM_INPUT_SIZE = 1024
# ============================================================


def load_image(image_path: str) -> np.ndarray:
    """Load and resize an image to MEDSAM_INPUT_SIZE."""
    img = Image.open(image_path).convert('RGB')
    img_resized = img.resize((MEDSAM_INPUT_SIZE, MEDSAM_INPUT_SIZE), Image.Resampling.BILINEAR)
    return np.array(img_resized)


@torch.no_grad()
def run_inference(
    model: SamModel,
    processor: SamProcessor,
    image_np: np.ndarray,
    device: torch.device,
    threshold: float = 0.5,
) -> np.ndarray:
    """
    Run MedSAM inference on a single pre-resized image array.

    Args:
        model:     Loaded SamModel (fine-tuned)
        processor: SamProcessor matching the model
        image_np:  RGB uint8 array of shape (H, W, 3)
        device:    torch device
        threshold: Sigmoid threshold for binary mask

    Returns:
        Binary mask as float32 numpy array of shape (H, W)
    """
    input_box = [[0, 0, MEDSAM_INPUT_SIZE, MEDSAM_INPUT_SIZE]]
    inputs = processor(images=image_np, input_boxes=[input_box], return_tensors="pt")
    inputs = {k: v.squeeze(0).unsqueeze(0).to(device) for k, v in inputs.items()}

    outputs = model(
        pixel_values=inputs['pixel_values'],
        input_boxes=inputs['input_boxes'],
        multimask_output=False,
    )

    pred = outputs.pred_masks
    while pred.dim() > 3:
        pred = pred.squeeze(1)

    pred_binary = (torch.sigmoid(pred) > threshold).float()
    return pred_binary.squeeze().cpu().numpy()


def save_outputs(
    image_np: np.ndarray,
    pred_mask: np.ndarray,
    output_path_stem: str,
    save_vis: bool = True,
) -> dict:
    """Save predicted mask (.npy) and optional visualization (.png)."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path_stem)), exist_ok=True)

    npy_path = output_path_stem + '_mask.npy'
    np.save(npy_path, pred_mask.astype(np.float32))

    result = {'mask_path': npy_path}

    if save_vis:
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))

        axes[0].imshow(image_np)
        axes[0].set_title('Input Image')
        axes[0].axis('off')

        axes[1].imshow(image_np)
        axes[1].imshow(pred_mask, cmap='Blues', alpha=0.5)
        axes[1].set_title(f'Predicted Mask\nCoverage: {pred_mask.mean()*100:.1f}%')
        axes[1].axis('off')

        plt.tight_layout()
        png_path = output_path_stem + '_vis.png'
        plt.savefig(png_path, dpi=150, bbox_inches='tight')
        plt.close()
        result['vis_path'] = png_path

    return result


def collect_samples(args) -> list[dict]:
    """Build a list of dicts with keys: image_path, stem."""
    samples = []
    IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}

    if args.input_csv:
        df = pd.read_csv(args.input_csv)
        if args.image_col not in df.columns:
            raise ValueError(f"Column '{args.image_col}' not found. Available: {list(df.columns)}")
        for _, row in df.iterrows():
            img_path = str(row[args.image_col])
            stem = os.path.splitext(os.path.basename(img_path))[0]
            samples.append({'image_path': img_path, 'stem': stem})

    elif args.input:
        path = args.input
        if os.path.isfile(path):
            stem = os.path.splitext(os.path.basename(path))[0]
            samples.append({'image_path': path, 'stem': stem})
        elif os.path.isdir(path):
            for fname in sorted(os.listdir(path)):
                if os.path.splitext(fname)[1].lower() in IMAGE_EXTS:
                    full = os.path.join(path, fname)
                    stem = os.path.splitext(fname)[0]
                    samples.append({'image_path': full, 'stem': stem})
        else:
            raise FileNotFoundError(f"--input path not found: {path}")

    return samples


def main():
    parser = argparse.ArgumentParser(
        description='MedSAM inference for OCT layer segmentation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
  bash run_inference.sh

  python medsam_inference.py --input scan.png
  python medsam_inference.py --input /data/oct_bscans/
  python medsam_inference.py --input_csv data.csv --image_col file_path_coris
        """
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--input', type=str,
                             help='Path to a single image or directory of images')
    input_group.add_argument('--input_csv', type=str,
                             help='Path to a CSV file containing image paths')

    parser.add_argument('--image_col', type=str, default='file_path_coris',
                        help='CSV column containing image paths (default: file_path_coris)')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to trained .pt checkpoint')
    parser.add_argument('--output', type=str, default='./medsam_inference_output',
                        help='Output directory')
    parser.add_argument('--device', type=int, default=0,
                        help='CUDA device index (default: 0); use -1 for CPU')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Sigmoid threshold for binary mask (default: 0.5)')
    parser.add_argument('--no_vis', action='store_true',
                        help='Skip saving visualization PNGs')

    args = parser.parse_args()

    # Device
    if args.device == -1 or not torch.cuda.is_available():
        device = torch.device('cpu')
        print("Running on CPU")
    else:
        device = torch.device(f'cuda:{args.device}')
    print(f"Device: {device}")

    # Load model
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    print(f"Loading base model: {MEDSAM_MODEL}")
    processor = SamProcessor.from_pretrained(MEDSAM_MODEL)
    model = SamModel.from_pretrained(MEDSAM_MODEL)

    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval().to(device)

    ckpt_meta = {k: v for k, v in ckpt.items() if k not in ('model_state_dict', 'optimizer_state_dict')}
    print(f"Checkpoint metadata: {ckpt_meta}")

    # Collect samples
    samples = collect_samples(args)
    if not samples:
        print("No samples found. Check your --input / --input_csv arguments.")
        return
    print(f"\nRunning inference on {len(samples)} image(s)")

    os.makedirs(args.output, exist_ok=True)

    # Inference loop
    rows = []
    for sample in tqdm(samples, desc='Inference'):
        img_path = sample['image_path']
        stem     = sample['stem']

        if not os.path.exists(img_path):
            print(f"  [Warning] Image not found, skipping: {img_path}")
            continue

        image_np  = load_image(img_path)
        pred_mask = run_inference(model, processor, image_np, device, args.threshold)

        out_stem = os.path.join(args.output, stem)
        result   = save_outputs(
            image_np=image_np,
            pred_mask=pred_mask,
            output_path_stem=out_stem,
            save_vis=not args.no_vis,
        )
        rows.append({
            'image_path': img_path,
            'mask_path':  result['mask_path'],
            'vis_path':   result.get('vis_path', ''),
        })

    # Save results CSV and summary
    results_df = pd.DataFrame(rows)
    csv_path = os.path.join(args.output, 'inference_results.csv')
    results_df.to_csv(csv_path, index=False)

    summary = {
        'n_samples':  len(rows),
        'checkpoint': args.checkpoint,
        'threshold':  args.threshold,
        'output_dir': args.output,
    }
    json_path = os.path.join(args.output, 'inference_summary.json')
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone! Results saved to: {args.output}")
    print(f"  Per-image CSV : {csv_path}")
    print(f"  Summary JSON  : {json_path}")


if __name__ == '__main__':
    main()