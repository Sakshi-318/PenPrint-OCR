# Handwriting and Printed Text OCR Web App
<br>
<br>
A Flask-based web application that uses OpenCV, Tesseract, and optionally PaddleOCR to perform Optical Character Recognition on uploaded images.<br>
 The application intelligently detects whether the text is handwritten or printed and applies optimized pre-processing and OCR configurations for improved accuracy.
<br>
<br>
## Features
<br>
- Text Type Detection: Automatically determines if the text is printed or handwritten.<br>
- Adaptive Pre-processing: Applies different image pre-processing techniques based on the detected text type.<br>
- Multi-Engine Support: Uses Tesseract and can optionally use PaddleOCR for comparison.<br>
- Confidence Scoring: Displays the confidence score of the best OCR result.<br>
- Web Interface: A simple and intuitive web interface for uploading images and viewing results.<br>
