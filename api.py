import streamlit as st
import easyocr
import numpy as np
from PIL import Image
import io
from pdf2image import convert_from_bytes
from flask import Flask, request, jsonify
from flask_cors import CORS
import time

# --- 1. CONFIGURATION & INITIALIZATION ---

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # This allows your HTML file to talk to this server

# Initialize EasyOCR reader once
@st.cache_resource
def load_easyocr_reader():
    """Load the EasyOCR reader into memory."""
    print("Loading EasyOCR model...")
    return easyocr.Reader(['hi', 'en'])

reader = load_easyocr_reader()
print("EasyOCR model loaded.")

# --- 2. API ENDPOINT ---

@app.route('/ocr', methods=['POST'])
def process_ocr():
    """
    This function is called when the HTML frontend sends a file.
    """
    print("Received a request...")
    
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    try:
        start_time = time.time()
        file_bytes = file.read()
        file_type = file.mimetype
        
        all_extracted_text = []

        # --- PDF Processing Logic ---
        if file_type == "application/pdf":
            print("Processing PDF...")
            images = convert_from_bytes(file_bytes)
            
            for i, page_image in enumerate(images):
                page_array = np.array(page_image)
                page_results = reader.readtext(page_array)
                page_text = "\n".join([text for (bbox, text, prob) in page_results])
                all_extracted_text.append(f"--- Page {i + 1} ---\n{page_text}")
        
        # --- Image Processing Logic ---
        else:
            print("Processing Image...")
            image = Image.open(io.BytesIO(file_bytes))
            image_np = np.array(image)
            results = reader.readtext(image_np)
            all_extracted_text = ["\n".join([text for (bbox, text, prob) in results])]

        end_time = time.time()
        print(f"Processing finished in {end_time - start_time:.2f}s")
        
        # Send the results back to the frontend
        return jsonify({
            "extracted_text": "\n\n".join(all_extracted_text)
        })

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": str(e)}), 500

# --- 3. RUN THE APP ---
if __name__ == '__main__':
    # This runs the web server
    # host='0.0.0.0' means it's accessible on your local network
    app.run(debug=True, host='0.0.0.0', port=5000)
