"""
PDF Processor v5: Automated OCR and Document Analysis using PaddleOCR and Gemini.

This script processes PDF documents by:
1. Converting PDF pages to high-resolution images.
2. Performing OCR and Layout Analysis using PaddleOCR.
3. Cropping specific document regions (charts, tables, figures).
4. Providing LangChain-compatible tools for deep analysis of these regions using Gemini VLM.

Organized for readability and modularity.
"""

import os
import sys
import time
import types
import base64
import subprocess
from io import BytesIO
from dataclasses import dataclass
from typing import List, Dict, Any

from PIL import Image
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps
from IPython.display import display
from pdf2image import convert_from_path

# LangChain and Gemini Imports
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# =============================================================================
# 1. COMPATIBILITY SHIM
# =============================================================================
# PaddleOCR depends on an older LangChain module structure. 
# We inject fake modules into sys.modules to satisfy these legacy imports.

def setup_langchain_shim():
    """Sets up compatibility shims for PaddleOCR's LangChain dependencies."""
    try:
        # Shim for langchain.docstore.document
        langchain_docstore = types.ModuleType('langchain.docstore')
        sys.modules['langchain.docstore'] = langchain_docstore
        
        langchain_docstore_document = types.ModuleType('langchain.docstore.document')
        sys.modules['langchain.docstore.document'] = langchain_docstore_document
        langchain_docstore_document.Document = Document
        
        # Shim for langchain.text_splitter
        langchain_text_splitter = types.ModuleType('langchain.text_splitter')
        langchain_text_splitter.RecursiveCharacterTextSplitter = RecursiveCharacterTextSplitter
        sys.modules['langchain.text_splitter'] = langchain_text_splitter
    except ImportError as e:
        print(f"Warning: Could not set up compatibility shim: {e}")

setup_langchain_shim()

# Now safe to import PaddleOCR
from paddleocr import PaddleOCR, LayoutDetection

# =============================================================================
# 2. DATA MODELS
# =============================================================================

@dataclass
class LayoutRegion:
    """Represents a detected region in the document (e.g., table, chart)."""
    region_id: int
    region_type: str
    bbox: list  # [x1, y1, x2, y2]
    confidence: float

@dataclass
class OCRRegion:
    """Represents a text region detected by OCR."""
    text: str
    bbox: list  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    confidence: float
    
    @property
    def bbox_xyxy(self) -> list:
        """Converts polygon bbox to [x1, y1, x2, y2] format."""
        x_coords = [p[0] for p in self.bbox]
        y_coords = [p[1] for p in self.bbox]
        return [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]

# =============================================================================
# 3. CONFIGURATION & PROMPTS
# =============================================================================

class Config:
    """Global configuration and prompts."""
    # File Paths
    INPUT_PDF = "./input/Input.pdf"
    OUTPUT_IMAGE_DIR = "images"
    DEFAULT_PAGE_IMAGE = "page_5.png"
    
    # OCR Settings
    OCR_VERSION = 'PP-OCRv4'
    LANG = 'en'
    USE_GPU = False
    
    # LLM Settings
    GEMINI_MODEL = "gemini-2.5-flash-lite"
    MAX_RETRIES = 3
    RETRY_DELAY = 15
    
    # Analysis Prompts
    CHART_PROMPT = """You are a Chart Analysis specialist. 
Analyze this chart/figure image and extract:
1. **Chart Type**: (line, bar, scatter, pie, etc.)
2. **Title**: (if visible)
3. **Axes**: X-axis label, Y-axis label, and tick values
4. **Data Points**: Key values (peaks, troughs, endpoints)
5. **Trends**: Overall pattern description
Return JSON: {"chart_type": "...", "title": "...", "x_axis": {...}, "y_axis": {...}, "key_data_points": [...], "trends": "..." }"""

    TABLE_PROMPT = """You are a Table Extraction specialist. 
Extract structured data from this table image.
1. **Identify Structure**: Column headers, row labels, data cells
2. **Extract All Data**: Preserve exact values
3. **Handle Special Cases**: Merged cells, empty cells as null
Return JSON: {"table_title": "...", "column_headers": [...], "rows": [{"row_label": "...", "values": [...]}, ...], "notes": "..." }"""

# =============================================================================
# 4. UTILITY FUNCTIONS
# =============================================================================

def image_to_base64(img: Image.Image) -> str:
    """Converts a PIL Image to a base64 encoded PNG string."""
    buffer = BytesIO()
    img.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode('utf-8')

def crop_region(image: Image.Image, bbox: list, padding: int = 10) -> Image.Image:
    """Crops a region from an image with optional padding."""
    x1, y1, x2, y2 = bbox
    left = max(0, x1 - padding)
    top = max(0, y1 - padding)
    right = min(image.width, x2 + padding)
    bottom = min(image.height, y2 + padding)
    return image.crop((left, top, right, bottom))

# =============================================================================
# 5. CORE PROCESSOR CLASSES
# =============================================================================

class DocumentAnalyzer:
    """Handles the heavy lifting of OCR, Layout analysis, and Image processing."""
    
    def __init__(self):
        # Initialize PaddleOCR engines
        self.ocr_engine = PaddleOCR(use_angle_cls=False, lang=Config.LANG, ocr_version=Config.OCR_VERSION)
        self.layout_engine = LayoutDetection()
        self.os_env_setup()

    def os_env_setup(self):
        """Sets up necessary OS environment variables."""
        os.environ['DISABLE_MODEL_SOURCE_CHECK'] = 'True'
        if not os.getenv("GOOGLE_API_KEY"):
            print("WARNING: GOOGLE_API_KEY is not set. Agent tools will be disabled.")

    def convert_pdf_to_images(self, pdf_path: str):
        """Converts PDF pages to PNG images saved in the output directory."""
        if not os.path.exists(Config.OUTPUT_IMAGE_DIR):
            os.makedirs(Config.OUTPUT_IMAGE_DIR)
        
        print(f"Converting {pdf_path} to images...")
        images = convert_from_path(pdf_path, dpi=300, output_folder=Config.OUTPUT_IMAGE_DIR)
        return images

    def perform_ocr(self, image_path: str) -> List[OCRRegion]:
        """Runs OCR on the given image and returns structured OCR regions."""
        print(f"Performing OCR on {image_path}...")
        result = self.ocr_engine.predict(image_path)
        page = result[0]
        
        ocr_list = []
        for text, score, box in zip(page['rec_texts'], page['rec_scores'], page['rec_polys']):
            ocr_list.append(OCRRegion(
                text=text,
                bbox=box.astype(int).tolist(),
                confidence=score
            ))
        return ocr_list, page # Return page for raw data access if needed

    def perform_layout_analysis(self, image_path: str) -> List[LayoutRegion]:
        """Runs Layout Analysis to find charts, tables, etc."""
        print(f"Performing Layout Analysis on {image_path}...")
        layout_result = self.layout_engine.predict(image_path)
        
        layout_list = []
        for i, box in enumerate(layout_result[0]['boxes']):
            layout_list.append(LayoutRegion(
                region_id=i,
                region_type=box['label'],
                bbox=[int(x) for x in box['coordinate']],
                confidence=box['score']
            ))
        # Sort by confidence
        return sorted(layout_list, key=lambda x: x.confidence, reverse=True)

# =============================================================================
# 6. GLOBAL STATE & REGION STORAGE (For Tools)
# =============================================================================

# These variables need to be globally accessible for LangChain tools
region_images: Dict[int, Dict[str, Any]] = {}

def prepare_region_images(pil_img: Image.Image, layout_regions: List[LayoutRegion]):
    """Crops and stores region images in a global dictionary for tool access."""
    global region_images
    region_images.clear()
    for region in layout_regions:
        cropped = crop_region(pil_img, region.bbox)
        region_images[region.region_id] = {
            'image': cropped,
            'base64': image_to_base64(cropped),
            'type': region.region_type,
            'bbox': region.bbox
        }

# =============================================================================
# 7. LLM / VLM INTEGRATION
# =============================================================================

def get_llm():
    """Initializes and returns the Gemini LLM if API key is present."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return None
    
    try:
        return ChatGoogleGenerativeAI(model=Config.GEMINI_MODEL, temperature=0)
    except Exception as e:
        print(f"Error initializing LLM: {e}")
        return None

llm = get_llm()

def call_vlm_with_image(image_base64: str, prompt: str) -> str:
    """Sends an image and prompt to the VLM with retry logic and backoff."""
    if not llm:
        return "Error: LLM not initialized. Check API key."
        
    delay = Config.RETRY_DELAY
    for attempt in range(Config.MAX_RETRIES):
        try:
            message = HumanMessage(
                content=[
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": f"data:image/png;base64,{image_base64}"}
                ]
            )
            response = llm.invoke([message])
            return response.content
        except Exception as e:
            err_str = str(e)
            if any(code in err_str for code in ["429", "RESOURCE_EXHAUSTED", "500", "503"]):
                print(f"Transient error (attempt {attempt+1}). Retrying in {delay}s...")
                time.sleep(delay)
                delay *= 2
            else:
                print(f"VLM Error: {e}")
                return f"Error calling VLM: {e}"
    return "Error: Max retries exceeded for VLM call."

# =============================================================================
# 8. LANGCHAIN TOOLS
# =============================================================================

@tool
def AnalyzeChart(region_id: int) -> str:
    """Analyze a chart or figure region using VLM. Use for charts, graphs, or figures."""
    if region_id not in region_images:
        return f"Error: Region {region_id} not found."
    
    data = region_images[region_id]
    if data['type'] not in ['chart', 'figure']:
        print(f"Warning: Region {region_id} is type '{data['type']}', not chart/figure.")
        
    return call_vlm_with_image(data['base64'], Config.CHART_PROMPT)

@tool
def AnalyzeTable(region_id: int) -> str:
    """Extract structured data from a table region using VLM."""
    if region_id not in region_images:
        return f"Error: Region {region_id} not found."
    
    data = region_images[region_id]
    if data['type'] != 'table':
        print(f"Warning: Region {region_id} is type '{data['type']}', not table.")
        
    return call_vlm_with_image(data['base64'], Config.TABLE_PROMPT)

# =============================================================================
# 9. VISUALIZATION
# =============================================================================

def visualize_results(image_path: str, layout_regions: List[LayoutRegion], ocr_regions: List[OCRRegion]):
    """Standard visualization of OCR and Layout results."""
    # This combines the logic from original visualize_layout and OCR plotting
    img = cv2.imread(image_path)
    if img is None: return
    
    # 1. Plot OCR Boxes
    ocr_img = img.copy()
    for reg in ocr_regions:
        pts = np.array(reg.bbox, dtype=int)
        cv2.polylines(ocr_img, [pts], True, (0, 255, 0), 2)
    
    # 2. Plot Layout Boxes
    layout_img = img.copy()
    labels = list(set(r.region_type for r in layout_regions))
    cmap = colormaps.get_cmap('tab20')
    color_map = {label: (int(cmap(i%20)[2]*255), int(cmap(i%20)[1]*255), int(cmap(i%20)[0]*255)) 
                 for i, label in enumerate(labels)}
    
    for reg in layout_regions:
        if reg.confidence < 0.5: continue
        color = color_map[reg.region_type]
        x1, y1, x2, y2 = reg.bbox
        cv2.rectangle(layout_img, (x1, y1), (x2, y2), color, 3)
        cv2.putText(layout_img, f"{reg.region_id}: {reg.region_type}", (x1, y1-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Display using Matplotlib
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 12))
    ax1.imshow(cv2.cvtColor(ocr_img, cv2.COLOR_BGR2RGB))
    ax1.set_title("OCR Text Detection")
    ax1.axis('off')
    
    ax2.imshow(cv2.cvtColor(layout_img, cv2.COLOR_BGR2RGB))
    ax2.set_title("Document Layout Detection")
    ax2.axis('off')
    plt.show()

# =============================================================================
# 10. MAIN EXECUTION
# =============================================================================

def main():
    analyzer = DocumentAnalyzer()
    
    # 1. Convert PDF
    if not os.path.exists(Config.INPUT_PDF):
        print(f"Error: {Config.INPUT_PDF} not found.")
        return
    analyzer.convert_pdf_to_images(Config.INPUT_PDF)
    
    # 2. Analyze specific page (e.g. page 5)
    image_path = Config.DEFAULT_PAGE_IMAGE
    if not os.path.exists(image_path):
        # Allow checking in output_dir if not in root
        image_path = os.path.join(Config.OUTPUT_IMAGE_DIR, image_path)
        if not os.path.exists(image_path):
            print(f"Error: Could not find {Config.DEFAULT_PAGE_IMAGE}")
            return

    # 3. Running Analysis
    ocr_results, raw_page = analyzer.perform_ocr(image_path)
    layout_results = analyzer.perform_layout_analysis(image_path)
    
    print(f"\nDetected {len(layout_results)} layout regions and {len(ocr_results)} OCR fragments.")
    
    # 4. Visualization
    visualize_results(image_path, layout_results, ocr_results)
    
    # 5. Cropping and Storage
    pil_img = Image.open(image_path)
    prepare_region_images(pil_img, layout_results)
    
    # 6. Tool Testing
    if llm:
        print("\n--- Testing Analysis Tools ---")
        
        # Test Chart Analysis
        charts = [r for r in layout_results if r.region_type == 'chart']
        if charts:
            print(f"Testing AnalyzeChart on Region {charts[0].region_id}")
            print(AnalyzeChart.invoke({"region_id": charts[0].region_id})[:500])
        
        # Test Table Analysis
        tables = [r for r in layout_results if r.region_type == 'table']
        if tables:
            print(f"Testing AnalyzeTable on Region {tables[0].region_id}")
            print(AnalyzeTable.invoke({"region_id": tables[0].region_id})[:500])
    else:
        print("\nSkipping tool testing (LLM not available).")

if __name__ == "__main__":
    main()
