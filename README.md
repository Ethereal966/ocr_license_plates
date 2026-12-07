# Automated Optical Character Recognition (OCR) for License Plates

Computer Vision Final Project (#11) — **Group 1**
- Abdulaziz Almana (`202301515`)
- Muaid Aljaroudi (`202301465`)
- Othman Alsaad (`202000574`)

This project implements a license plate detection and OCR pipeline in Python using OpenCV and Tesseract OCR. It detects plate regions with contour, morphological, and color cues, corrects perspective tilt and skew, denoises and binarizes the plate crop, segments characters, and runs Tesseract 5 OCR with regional format post-processing (US, EU, UK, GCC).

## Setup

1. Install **Python 3.9+** and **Tesseract OCR 5.x** (`eng` language data):
   - **Windows**: `winget install UB-Mannheim.TesseractOCR` (or install from https://github.com/UB-Mannheim/tesseract/wiki)
   - **Ubuntu/Debian**: `sudo apt-get install tesseract-ocr`
   - **macOS**: `brew install tesseract`
2. Install the Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Datasets

1. **Kaggle Car License Plate Detection** (`andrewmvd/car-plate-detection`, 433 real vehicle images with PASCAL VOC XML annotations):
   ```bash
   python scripts/download_kaggle_dataset.py
   ```
   This downloads and places the dataset under `data/kaggle_car_plates/`. Ground-truth text labels for the verified real-photo OCR subset are in `data/kaggle_ocr_gt.json`.

2. **Multi-Region Sample Benchmark** (60 images across US, EU, UK, and GCC plates under different degradations):
   Already included in `data/sample_images/` with `ground_truth.json`. To regenerate it:
   ```bash
   python scripts/generate_test_dataset.py --seed 42
   ```

## Running the Project

### Interactive Demo Notebook
Open `ALPR_Demo.ipynb` in VS Code or Jupyter and run the cells to test the pipeline on sample images, Kaggle photos, new images, or a webcam feed:
```bash
jupyter notebook ALPR_Demo.ipynb
```

### Command-Line Interface
```bash
# Single image (saves 6-stage pipeline visualization)
python cli.py --image data/sample_images/sample_01_us_clean.jpg --region US --output-dir results/demo_out

# Batch folder to CSV
python cli.py --dir data/sample_images --region AUTO --csv-out results/batch_predictions.csv

# Webcam
python cli.py --webcam --region AUTO
```

### Python API
```python
from alpr import ALPRConfig, ALPRPipeline

pipeline = ALPRPipeline(ALPRConfig(region="AUTO"))
result = pipeline.process_file("data/sample_images/sample_01_us_clean.jpg")
if result.best_plate:
    print(result.best_plate.plate_text, result.best_plate.ocr_confidence)
```

## Reproducing Results

```bash
# Run unit and integration tests
pytest -v

# Run the 4-stage ablation study, Kaggle evaluation, and regenerate all figures/tables
python scripts/run_benchmark.py
```

All benchmark outputs (`benchmark_summary.json`, `ablation_study.csv`, `per_image_results.csv`, `kaggle_real_ocr.csv`, and plots under `results/figures/`) are saved in `results/`.

## Repository Layout

- `alpr/` — Core ALPR package (`config.py`, `detector.py`, `deskew.py`, `preprocessing.py`, `segmentation.py`, `ocr_engine.py`, `pipeline.py`, `visualizer.py`)
- `ALPR_Demo.ipynb` — Local interactive notebook for testing and live presentation demo
- `cli.py` — Command-line runner for single images, folders, and webcam
- `scripts/` — Dataset download (`download_kaggle_dataset.py`), sample generator (`generate_test_dataset.py`), and benchmark runner (`run_benchmark.py`)
- `tests/` — Unit and end-to-end pytest suite (`test_alpr.py`)
- `data/` — Sample images (`sample_images/`), Kaggle OCR annotations (`kaggle_ocr_gt.json`), and downloaded Kaggle dataset (`kaggle_car_plates/`)
- `results/` — Saved benchmark metrics, CSVs, and figures
