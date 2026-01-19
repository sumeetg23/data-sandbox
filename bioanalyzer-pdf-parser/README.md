# Bioanalyzer PDF Parser

A hybrid LLM + image processing pipeline for extracting electropherogram data from Agilent Bioanalyzer PDF reports.

## Overview

This tool uses a three-pass approach to extract structured data from Bioanalyzer PDF reports:

1. **Pass 1 (Layout Parsing)**: Convert PDF pages to images, extract text blocks and identify figure regions
2. **Pass 2 (Sample Extraction)**: Use Qwen2-VL vision-language model to extract sample names and metadata from tables and labels
3. **Pass 3 (Trace Digitization)**: Convert rasterized electropherogram traces to numerical signal arrays (bp vs fluorescence)

## Features

- **Automatic sample detection**: Extracts sample names from tables and text labels
- **VLM-powered extraction**: Uses Qwen2-VL for intelligent document understanding
- **Trace digitization**: Converts vector/raster plots to numerical data
- **Peak detection**: Automatically identifies peaks in electropherograms
- **Multiple output formats**: JSON, CSV, and plots
- **Flexible configuration**: Adjustable DPI, axis ranges, and processing options

## Installation

```bash
cd bioanalyzer-pdf-parser

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# For PDF rendering, you also need poppler:
# macOS: brew install poppler
# Ubuntu: sudo apt-get install poppler-utils
# Windows: Download from https://github.com/oschwartz10612/poppler-windows/releases
```

## Usage

### Command Line

```bash
# Basic usage
python -m src.pipeline path/to/bioanalyzer_report.pdf

# With all options
python -m src.pipeline path/to/report.pdf \
    --output ./results \
    --dpi 300 \
    --x-min 0 \
    --x-max 10380 \
    --json \
    --csv \
    --plot

# Without VLM (faster, uses regex only)
python -m src.pipeline path/to/report.pdf --no-vlm

# CPU only (no GPU)
python -m src.pipeline path/to/report.pdf --cpu
```

### Python API

```python
from src import BioanalyzerPipeline

# Initialize pipeline
pipeline = BioanalyzerPipeline(
    use_vlm=True,      # Use Qwen2-VL for extraction
    use_gpu=True,      # Use GPU acceleration
    dpi=300,           # PDF rendering resolution
    x_range=(0, 10380),  # X-axis range (bp)
    y_range=(0, 100),    # Y-axis range (FU)
    verbose=True
)

# Process a PDF
result = pipeline.process("path/to/bioanalyzer_report.pdf")

# Access extracted data
print(f"Found {len(result.samples)} samples:")
for sample in result.samples:
    print(f"  - {sample.name}: {sample.concentration} {sample.concentration_unit}")

# Access digitized signals
for signal in result.signals:
    print(f"Sample: {signal.sample_name}")
    print(f"  X range: {signal.x_values.min():.1f} - {signal.x_values.max():.1f} bp")
    print(f"  Peaks: {len(signal.peaks)}")

# Save results
result.save_json("output/results.json")
result.save_csv("output/")

# Generate plots
fig = pipeline.plot_signals(result, output_path="output/traces.png")

# Compare multiple samples
fig = pipeline.compare_signals(result, sample_names=["Sample1", "Sample2"])
```

### Working with Signals

```python
from src import TraceDigitizer, ElectropherogramSignal

digitizer = TraceDigitizer()

# Access signal data as numpy arrays
for signal in result.signals:
    x = signal.x_values  # Base pairs
    y = signal.y_values  # Fluorescence intensity
    
    # Access detected peaks
    for peak in signal.peaks:
        print(f"Peak at {peak['position_bp']:.1f} bp, height {peak['height_fu']:.1f}")
    
    # Normalize signal
    normalized = digitizer.normalize_signal(signal, method="minmax")
    
    # Identify markers
    markers = digitizer.identify_markers(signal)
    if markers["lower_marker"]:
        print(f"Lower marker at {markers['lower_marker']['position_bp']} bp")
```

## Output Format

### JSON Output

```json
{
  "pdf_path": "path/to/report.pdf",
  "extraction_date": "2025-01-19T10:30:00",
  "samples": [
    {
      "name": "Sample_1",
      "index": 0,
      "concentration": 12.5,
      "concentration_unit": "ng/μL",
      "size": 500,
      "size_unit": "bp",
      "electropherogram_page": 2
    }
  ],
  "signals": [
    {
      "sample_name": "Sample_1",
      "x_values": [0, 10.38, 20.76, ...],
      "y_values": [1.2, 1.5, 2.1, ...],
      "x_unit": "bp",
      "y_unit": "FU",
      "peaks": [
        {
          "position_bp": 35.0,
          "height_fu": 45.2,
          "width_bp": 5.3
        }
      ]
    }
  ]
}
```

### CSV Output

The `--csv` flag generates:
- `samples.csv`: Sample metadata table
- `signals/`: Folder with one CSV per sample (columns: bp, fluorescence)
- `peaks.csv`: All detected peaks across samples

## Supported Assays

This tool is designed for Agilent Bioanalyzer reports and supports:

- **HS DNA** (High Sensitivity DNA): Default x-range 0-10380 bp
- **DNA 1000**: Use `--x-max 1000`
- **DNA 7500**: Use `--x-max 7500`
- **RNA**: Use `--x-max 4000` (adjust as needed)

## Requirements

- Python 3.9+
- CUDA-compatible GPU (recommended for VLM)
- ~16GB RAM for VLM inference
- Poppler for PDF rendering

## Model Information

The pipeline uses **Qwen2-VL-7B-Instruct** for vision-language understanding:
- Downloaded automatically from HuggingFace on first run
- Requires ~15GB disk space
- GPU with 16GB+ VRAM recommended

To run without VLM (regex-only extraction):
```bash
python -m src.pipeline report.pdf --no-vlm
```

## Troubleshooting

### "Could not extract trace curve"
- Try increasing DPI: `--dpi 400`
- Check if the PDF contains vector graphics (this tool rasterizes them)

### VLM out of memory
- Use `--cpu` flag for CPU inference (slower)
- Or use `--no-vlm` for regex-only extraction

### Poppler not found
Install poppler for your system:
```bash
# macOS
brew install poppler

# Ubuntu/Debian
sudo apt-get install poppler-utils

# Windows
# Download from: https://github.com/oschwartz10612/poppler-windows/releases
# Add bin folder to PATH
```

## License

MIT License
