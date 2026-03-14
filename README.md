# Fake Currency Detection System

Desktop application for counterfeit currency screening using Python, OpenCV, scikit-image, and Tkinter. The project compares a trusted reference note against a test note and uses the Structural Similarity Index (SSIM) to highlight suspicious visual deviations.

## Features

- SSIM-based similarity scoring between reference and test note images
- OpenCV preprocessing pipeline with resize, grayscale conversion, blur, alignment, and contour extraction
- Tkinter GUI for selecting images and viewing detection results
- Difference heatmap and threshold mask for visual inspection
- Modular codebase that separates the detector, image utilities, and UI

## Project Structure

```text
fake currency detection system/
|-- app.py
|-- requirements.txt
|-- README.md
|-- currency_detector/
|   |-- __init__.py
|   |-- detector.py
|   |-- image_utils.py
|   `-- gui.py
`-- samples/
    |-- reference/
    `-- test/
```

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

## Workflow

1. Launch the Tkinter desktop application.
2. Select a clear image of a genuine currency note as the reference.
3. Select the note image to inspect.
4. Run detection to view:
   - similarity score
   - authenticity decision
   - suspicious regions highlighted on both notes
   - SSIM heatmap and threshold mask

## Notes

- Best results come from notes photographed flat, well-lit, and from similar angles.
- The default similarity threshold is set in `currency_detector/detector.py` and can be tuned for your dataset.
- This is a screening tool, not a legal or forensic guarantee of authenticity.
