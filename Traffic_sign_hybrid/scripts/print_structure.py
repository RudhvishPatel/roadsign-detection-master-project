#!/usr/bin/env python3
import os

# Configuration
ROOT_DIR   = "."         # Change this to your project path if not running in the root
MAX_DEPTH  = 4           # How deep to recurse
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".ppm"}

def print_tree(path, prefix="", depth=0):
    if depth > MAX_DEPTH:
        return

    try:
        entries = sorted(os.listdir(path))
    except PermissionError:
        return

    # Separate directories and non-image files
    dirs  = [e for e in entries if os.path.isdir(os.path.join(path, e))]
    files = [e for e in entries
             if os.path.isfile(os.path.join(path, e))
             and os.path.splitext(e)[1].lower() not in IMAGE_EXTS]

    for d in dirs:
        print(f"{prefix}├── {d}/")
        print_tree(os.path.join(path, d), prefix + "│   ", depth + 1)

    for f in files:
        print(f"{prefix}├── {f}")

if __name__ == "__main__":
    print("Project structure (excluding images):")
    print(f"└── {os.path.basename(os.getcwd())}/")
    print_tree(ROOT_DIR, prefix="    ")