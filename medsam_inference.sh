#!/bin/bash

CHECKPOINT="./weights/best_model.ckpt"
INPUT="./example.csv"   # path to image, directory, or CSV
OUTPUT="./output"
DEVICE=0
THRESHOLD=0.5
IMAGE_COL="file_path" # path to image column in the csv
NO_VIS=false # make the model save mask visualizations as pngs

python medsam_inference.py \
    --input "$INPUT" \
    --checkpoint "$CHECKPOINT" \
    --output "$OUTPUT" \
    --device $DEVICE \
    --threshold $THRESHOLD \
    --image_col $IMAGE_COL \
    $([ "$NO_VIS" = true ] && echo "--no_vis")