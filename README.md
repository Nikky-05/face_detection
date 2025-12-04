# Face Detection Utility

Simple face detection tool using OpenCV Haar cascades.

Quick setup (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Usage examples:

```powershell
# Run webcam mode (press 'q' to quit, 's' to save a snapshot)
python .\app.py --mode webcam

# Detect faces in a single image and save annotated output
python .\app.py --mode image -i .\photo.jpg -o .\annotated_photo.jpg --show

# Process all images in a folder and save annotated copies to an output folder
python .\app.py --mode folder -i .\images -o .\annotated_images

# Match selfie and document (POC)
# Selfie from webcam:
python .\app.py --mode match -i webcam -o .\path\to\document.jpg --show

# Selfie from file:
python .\app.py --mode match -i .\selfie.jpg -o .\document.jpg --show

Web UI (Flask)
----------------
Run a lightweight web interface to upload or capture a selfie and a document image:

PowerShell:

```powershell
# activate virtual env first as above
pip install -r requirements.txt
python .\web_app.py
# then open http://127.0.0.1:5000 in your browser
```

The web UI lets you start your webcam, capture a selfie, upload a document image, and view the similarity percentage and face crops.
```

Notes:
- The script uses OpenCV's bundled Haar cascade: `haarcascade_frontalface_default.xml`.
- `--show` will open image windows (requires a GUI environment).
- Tweak `--scale` and `--neighbors` to adjust detection sensitivity.
- For better matching accuracy, install `face_recognition` (depends on `dlib`). If you cannot install it, the script falls back to an ORB keypoint matcher.
