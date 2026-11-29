import os
import shutil
import random
from tqdm import tqdm

#############################################
# Configuration: Set Your Paths Here
#############################################

# Folder where all annotation JSON files are stored
annotations_folder = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_annotations'

# Image folders (list all folders that might contain the corresponding images)
image_folders = [
    '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_image'
]

# Destination folders for the split data
dest_train_ann = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_train/annotations'
dest_train_img = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_train/images'
dest_test_ann  = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_test/annotations'
dest_test_img  = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_test/images'
dest_val_ann   = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_val/annotations'
dest_val_img   = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_val/annotations'

# Create destination directories if they don't exist
for folder in [dest_train_ann, dest_train_img, dest_test_ann, dest_test_img, dest_val_ann, dest_val_img]:
    os.makedirs(folder, exist_ok=True)

#############################################
# Task 1: Analyze Annotation Files
#############################################

# List all annotation files (assumes .json extension)
all_annotations = [f for f in os.listdir(annotations_folder) if f.lower().endswith('.json')]
all_annotations.sort()  # Sorting to ensure a consistent order

# Select the top 1,200 annotation files
selected_annotations = all_annotations[:1200]
# Extract base names (without extension) to be used for matching images
selected_keys = [os.path.splitext(f)[0] for f in selected_annotations]

#############################################
# Task 2: Segregate Keys into Train, Test, and Validation
#############################################

# Split the keys into 1,000 for training, 100 for testing, and 100 for validation
train_keys = selected_keys[:1000]
test_keys  = selected_keys[1000:1100]
val_keys   = selected_keys[1100:1200]

print(f"Total keys selected: {len(selected_keys)}")
print(f"Train: {len(train_keys)} keys, Test: {len(test_keys)} keys, Val: {len(val_keys)} keys")

#############################################
# Task 3: Find and Copy Matching Images and Annotations
#############################################

def find_image(key, folders, ext='.jpg'):
    """
    Search for an image file named `key + ext` in the provided list of folders.
    Returns the full path if found, else returns None.
    """
    for folder in folders:
        path = os.path.join(folder, key + ext)
        if os.path.exists(path):
            return path
    return None

def copy_files(keys, dest_ann_folder, dest_img_folder):
    """
    For each key in keys, copy the annotation file from the annotations_folder
    and the corresponding image (found in image_folders) to the respective destination folders.
    Each line in the output will be a matched pair.
    """
    ann_copied = 0
    img_copied = 0
    for key in tqdm(keys, desc="Copying files"):
        ann_src = os.path.join(annotations_folder, key + '.json')
        img_src = find_image(key, image_folders, ext='.jpg')
        
        if os.path.exists(ann_src):
            dest_ann = os.path.join(dest_ann_folder, key + '.json')
            shutil.copy2(ann_src, dest_ann)
            ann_copied += 1
        else:
            print(f"Warning: Annotation {key}.json not found.")

        if img_src is not None:
            dest_img = os.path.join(dest_img_folder, key + '.jpg')
            shutil.copy2(img_src, dest_img)
            img_copied += 1
        else:
            print(f"Warning: Image {key}.jpg not found in any source folder.")
    
    print(f"Copied {ann_copied} annotation files to {dest_ann_folder}")
    print(f"Copied {img_copied} image files to {dest_img_folder}")

print("Copying training files...")
copy_files(train_keys, dest_train_ann, dest_train_img)
print("Copying testing files...")
copy_files(test_keys, dest_test_ann, dest_test_img)
print("Copying validation files...")
copy_files(val_keys, dest_val_ann, dest_val_img)

print("All files have been successfully copied and segregated.")