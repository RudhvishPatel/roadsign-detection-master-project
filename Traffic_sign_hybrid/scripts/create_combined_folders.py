import os

# Set your local base path
base_path = "/Users/rudhvishpatel/Documents/Depaul Work/Computer_vision/Traffic_sign_hybrid/data/combined"

splits = ["train", "val", "test"]
subsets = ["coco_sub", "gtsrb", "tt100k"]

for split in splits:
    for subset in subsets:
        img_dir = os.path.join(base_path, "images", split, subset)
        lbl_dir = os.path.join(base_path, "labels", split, subset)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

print("✅ Combined folder structure created successfully.")