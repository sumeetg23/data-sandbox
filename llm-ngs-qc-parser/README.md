# VLM-based Bioanalyzer Report Analyzer

An automated pipeline for processing and analyzing Next-Gen Sequencing (NGS) Quality Control (QC) reports using AI vision and OCR.

## Overview
This tool automates the extraction of data from Bioanalyzer/Tapestation PDF reports. It uses **PaddleOCR** for high-precision text and layout detection and **Google Gemini 1.5/2.0** (Vision-Language Models) to intelligently interpret charts, graphs, and complex tables.

## Key Features
- **Intelligent Layout Analysis**: Automatically detects charts, tables, and headers within medical and scientific PDF documents.
- **VLM-Powered Extraction**: Uses Gemini to "read" charts and extract data points that traditional OCR cannot capture.
- **Robust Rate Limiting**: Built-in exponential backoff and retry logic to handle Gemini API quotas effectively.
- **High Resolution Processing**: Converts PDFs at 300 DPI for maximum OCR accuracy.

## Project Structure
- `VLMbased_BioA_Report_Analyzer.py`: The main execution script.
- `input/`: Directory for input PDF reports (default filename: `Input.pdf`).
- `images/`: Temporary storage for processed page images and cropped regions.

## Setup
1. **Environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install paddleocr paddlepaddle langchain-google-genai pdf2image pillow opencv-python numpy matplotlib
   ```

2. **Dependencies**:
   Requires `poppler` for PDF-to-image conversion.
   ```bash
   brew install poppler
   ```

3. **API Key**:
   Export your Google AI Studio API key:
   ```bash
   export GOOGLE_API_KEY='your_key_here'
   ```

## Usage
Place your PDF in the `input/` folder as `Input.pdf` and run:
```bash
python VLMbased_BioA_Report_Analyzer.py
```

## Technologies Used
- **PaddleOCR**: Document layout and text recognition.
- **LangChain**: AI agent and tool orchestration.
- **Google Gemini**: Vision-Language Model for deep data analysis.
- **OpenCV & PIL**: Image manipulation and visualization.
