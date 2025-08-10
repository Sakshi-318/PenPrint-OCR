import os
from flask import Flask, request, render_template, redirect, url_for
from PIL import Image, ImageEnhance
import pytesseract
import cv2
import numpy as np
from decouple import config
import time

try:
    from paddleocr import PaddleOCR
    PADDLE_AVAILABLE = True
    paddle_ocr = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
except ImportError:
    PADDLE_AVAILABLE = False
    paddle_ocr = None
    print("PaddleOCR not available. Install with: pip install paddlepaddle paddleocr")

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

pytesseract.pytesseract.tesseract_cmd = r'D:\Tesseract-OCR\tesseract.exe'

def detect_text_type(image_path):
    """
    Detect if the image contains printed text or handwritten text
    Returns: 'printed', 'handwritten', or 'mixed'
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return 'unknown'
    
    rectangularity_scores = []
    size_variations = []
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 50:  
            x, y, w, h = cv2.boundingRect(contour)
            rect_area = w * h
            rectangularity = area / rect_area if rect_area > 0 else 0
            rectangularity_scores.append(rectangularity)
            size_variations.append(area)
    
    if not rectangularity_scores:
        return 'unknown'
    
    avg_rectangularity = np.mean(rectangularity_scores)
    size_variation_coeff = np.std(size_variations) / np.mean(size_variations) if np.mean(size_variations) > 0 else 0
    
    if avg_rectangularity > 0.7 and size_variation_coeff < 0.5:
        return 'printed'
    elif avg_rectangularity < 0.5 or size_variation_coeff > 0.8:
        return 'handwritten'
    else:
        return 'mixed'

def preprocess_printed_text(image_path):
    """
    Preprocessing optimized for printed text, especially older prints
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image from {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    enhanced = cv2.convertScaleAbs(gray, alpha=1.8, beta=-30)
    
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)
    
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    return Image.fromarray(cleaned)

def preprocess_handwritten_text(image_path):
    """
    Preprocessing optimized for handwritten text
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image from {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    height, width = gray.shape
    if min(height, width) < 800:
        scale_factor = 1.5
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)
        gray = cv2.resize(gray, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    
    denoised = cv2.medianBlur(gray, 3)
    
    enhanced = cv2.convertScaleAbs(denoised, alpha=1.2, beta=10)
    
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 1))
    lines = cv2.morphologyEx(enhanced, cv2.MORPH_OPEN, horizontal_kernel)
    lines_mask = cv2.dilate(lines, horizontal_kernel, iterations=1)
    no_lines = cv2.subtract(enhanced, lines_mask)
    
    binary = cv2.adaptiveThreshold(no_lines, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                 cv2.THRESH_BINARY, 11, 2)
    
    return Image.fromarray(binary)

def tesseract_ocr(processed_img, text_type):
    """
    Run Tesseract OCR with configs optimized for text type
    """
    if text_type == 'printed':
        configs = [
            '--psm 6 --oem 1',  
            '--psm 4 --oem 1', 
            '--psm 1 --oem 0',  
        ]
    elif text_type == 'handwritten':
        configs = [
            '--psm 4 --oem 1',  
            '--psm 6 --oem 1', 
            '--psm 13 --oem 1',  
        ]
    else: 
        configs = [
            '--psm 4 --oem 1',
            '--psm 6 --oem 1',
        ]
    
    best_result = ("", 0, "")
    
    for config in configs:
        try:
            text = pytesseract.image_to_string(processed_img, lang='eng', config=config)
            
            if len(text.strip()) > 5:
                data = pytesseract.image_to_data(processed_img, config=config, output_type=pytesseract.Output.DICT)
                confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
                avg_confidence = sum(confidences) / len(confidences) if confidences else 0
                
                if avg_confidence > best_result[1]:
                    best_result = (text, avg_confidence, f"Tesseract {config}")
                
                if avg_confidence > 75:
                    break
            
        except Exception as e:
            print(f"Tesseract config failed: {config}, Error: {e}")
            continue
    
    return best_result

def paddleocr_extract(image_path):
    """
    Extract text using PaddleOCR
    """
    if not PADDLE_AVAILABLE:
        return ("PaddleOCR not available", 0, "")
    
    try:
        results = paddle_ocr.ocr(image_path, cls=True)
        
        if not results or not results[0]:
            return ("No text detected by PaddleOCR", 0, "PaddleOCR")
        
        full_text = []
        confidences = []
        
        for line in results[0]:
            if line and len(line) >= 2:
                text = line[1][0]
                conf = line[1][1]
                full_text.append(text)
                confidences.append(conf * 100) 
        
        combined_text = '\n'.join(full_text)
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0
        
        return (combined_text, avg_confidence, "PaddleOCR")
        
    except Exception as e:
        print(f"PaddleOCR failed: {e}")
        return (f"PaddleOCR error: {e}", 0, "PaddleOCR")

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    recognized_text = ""
    uploaded_image_url = None
    error_message = None
    confidence_score = None
    engine_used = None
    processing_time = None
    text_type = None
    all_results = []

    if request.method == 'POST':
        file = request.files.get('file')
        if not file or file.filename == '':
            error_message = 'No file selected.'
        elif file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            filename = file.filename
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            uploaded_image_url = url_for('static', filename='uploads/' + filename)

            try:
                start_time = time.time()
                
                text_type = detect_text_type(filepath)
                print(f"Detected text type: {text_type}")
                
                if text_type == 'printed':
                    processed_img = preprocess_printed_text(filepath)
                else:  
                    processed_img = preprocess_handwritten_text(filepath)
                
                tesseract_result = tesseract_ocr(processed_img, text_type)
                all_results.append(tesseract_result)
                
                if PADDLE_AVAILABLE:
                    paddle_result = paddleocr_extract(filepath)
                    all_results.append(paddle_result)
                
                best_result = max(all_results, key=lambda x: x[1])
                recognized_text, confidence_score, engine_used = best_result
                
                processing_time = round(time.time() - start_time, 2)
                print(f"Processing completed in {processing_time} seconds")
                print(f"Best result from {engine_used} with {confidence_score:.1f}% confidence")

            except Exception as e:
                error_message = f"An error occurred during OCR: {e}"
                processing_time = round(time.time() - start_time, 2) if 'start_time' in locals() else 0
        else:
            error_message = 'Invalid file type. Allowed: PNG, JPG, JPEG.'

    return render_template('index.html', 
                         recognized_text=recognized_text,
                         uploaded_image_url=uploaded_image_url,
                         error_message=error_message,
                         confidence_score=confidence_score,
                         engine_used=engine_used,
                         processing_time=processing_time,
                         text_type=text_type,
                         paddle_available=PADDLE_AVAILABLE,
                         all_results=all_results)

@app.route('/static/uploads/<filename>')
def uploaded_static_file(filename):
    return redirect(url_for('static', filename='uploads/' + filename))

if __name__ == '__main__':
    app.run(debug=True)