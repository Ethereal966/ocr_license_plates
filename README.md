# 11 - Automated License Plate Recognition (ALPR)

This project implements an Automated License Plate Recognition (ALPR) system using OpenCV and Tesseract OCR.

The system detects license plates from vehicle images and performs the following steps:
- Correcting perspective and skew
- Reducing image noise and normalizing illumination
- Segmenting characters
- Extracting alphanumeric text from the plates

It has multiple real-world applications, including automated gate access, smart parking, electronic toll collection, and traffic monitoring.

## Features

- Contour, morphological, and HSV color-based license plate detection
- Noise reduction using bilateral filtering and CLAHE
- License plate candidate scoring
- Perspective and skew correction
- Adaptive and Otsu thresholding
- Character segmentation
- Optical character recognition (Tesseract 5) with regional post-processing

## Dataset

In this project we used the **Kaggle Car License Plate Detection** dataset (`andrewmvd/car-plate-detection`):
- Dataset source: https://www.kaggle.com/datasets/andrewmvd/car-plate-detection

To download and place the Kaggle dataset under `data/kaggle_car_plates/`, run:
```bash
python scripts/download_kaggle_dataset.py
```

A 60-image multi-region sample dataset (US, EU, UK, and GCC plates) is already included under `data/sample_images/` (and can be regenerated using `python scripts/generate_test_dataset.py --seed 42`).

## Installation

1. Install Python 3.9+.
2. Install the Tesseract OCR engine (e.g., `winget install UB-Mannheim.TesseractOCR` on Windows, `brew install tesseract` on macOS, or `sudo apt-get install tesseract-ocr` on Linux).
3. Clone or download this repository.
4. Install the required libraries using:
   ```bash
   pip install -r requirements.txt
   ```
5. If necessary, configure the Tesseract executable path in `alpr/config.py` (`tesseract_cmd`).

## Usage

To run the interactive demo notebook, open and run `ALPR_Demo.ipynb` in VS Code or Jupyter.

To recognize a license plate from an image via the command line:
```bash
python cli.py --image data/sample_images/sample_01_us_clean.jpg --output-dir results/demo_out
```

Replace `sample_01_us_clean.jpg` with any existing image filename.

The recognized text is printed in the terminal, and intermediate processing images are saved in `results/demo_out/`. You can also run on a folder (`--dir`) or a webcam (`--webcam`).

## Evaluation

Run the benchmark using:
```bash
python scripts/run_benchmark.py
```

Run the automated tests using:
```bash
pytest -v
```

The benchmark evaluates:
- Plate candidate detection rate (Recall @ IoU >= 0.50 / 0.30 and Mean IoU)
- Exact plate recognition accuracy
- Character recognition accuracy (CRA)
- Character error rate (CER)

Detailed results are saved in `results/benchmark_summary.json`, `results/ablation_study.csv`, `results/per_image_results.csv`, `results/kaggle_real_ocr.csv`, and figures under `results/figures/`.

## Project Contribution

The implementation extends a basic contour-based OCR approach by introducing multi-pathway detection, geometric candidate scoring, perspective and skew correction, adaptive thresholding, character segmentation visualization, multi-view OCR fusion, and automated performance evaluation.

## Limitations

Performance may decrease with blurry images, poor lighting, tiny distant plates, decorative banners/borders, unusual plate shapes, multiple text rows, or non-Latin characters.

## References

- OpenCV: https://docs.opencv.org/
- Tesseract OCR: https://tesseract-ocr.github.io/
- Kaggle Car License Plate Detection dataset: https://www.kaggle.com/datasets/andrewmvd/car-plate-detection
