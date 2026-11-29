Road Sign Detection Dataset Preparation and Processing

1. Running the Scripts

Step 1: Execute file.py

The first step is to run the file.py script. This script will process the dataset and create three sections inside the Selected_images and selected_annotation folders:
	•	selected_train/
	•	selected_test/
	•	selected_val/

Ensure that file.py runs successfully before proceeding to the next step.

Step 2: Update Paths in ID_9.py

After running file.py, verify that all paths in ID_9.py are correct.
While I attempted to set them as relative paths, there are some issues, and manual verification is needed to ensure correct execution.
path/to/selected_train/images
	•	path/to/selected_test/images 
	•	path/to/selected_val/images

Important: If you face issues with paths, manually update them with absolute paths corresponding to your project directory.

⸻

2. Required Libraries for ID_9.py

The following libraries are essential for running ID_9.py. Please ensure they are installed in your environment before execution:
pip install numpy pandas opencv-python matplotlib scikit-learn
Alternatively, if you use requirements.txt, add these dependencies:
numpy    
pandas    
opencv-python    
matplotlib    
scikit-learn    
