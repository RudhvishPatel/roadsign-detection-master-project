#!/usr/bin/env bash
# detector/run_detector.sh
# Wrapper to run the traditional detector with optional gating.

set -e

PROJECT_ROOT="/Users/rudhvishpatel/Documents/Depaul Work/Computer_vision/Traffic_sign_hybrid"
DETECTOR_SCRIPT="$PROJECT_ROOT/detector/traditional_detector.py"
UTILS_MODULE="$PROJECT_ROOT/detector/utils.py"
CONFIG="$PROJECT_ROOT/detector/detector_config.yaml"

# Activate virtual environment if needed
# source /path/to/venv/bin/activate

echo "Starting detection pipeline..."
python3 "$DETECTOR_SCRIPT" --config "$CONFIG"
echo "Detection complete. Results in output/detections"

# Optional: run gating step on intermediate crops
# python3 - <<EOF
# from detector.utils import DetectorUtils
# utils = DetectorUtils(svm_path="models/svm_classifier.pkl",
#                       cnn_path="models/resnet_sign_cnn.pt",
#                       cnn_num_classes=NUM_CLASSES)
# # Load and classify patches here...
# EOF