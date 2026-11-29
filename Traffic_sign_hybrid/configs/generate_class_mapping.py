# configs/generate_class_mapping.py

import os
import json

# Set working directory
CONFIG_DIR = "/Users/rudhvishpatel/Documents/Depaul Work/Computer_vision/Traffic_sign_hybrid/configs"
os.chdir(CONFIG_DIR)

# Read class names
with open("combined_classes.txt", "r") as f:
    classes = [line.strip() for line in f if line.strip()]

# Create mapping
mappings = {cls: i for i, cls in enumerate(classes)}

# Save to JSON
with open("class_mappings.json", "w") as f:
    json.dump(mappings, f, indent=2)

print(f"Generated class_mappings.json with {len(mappings)} classes.")