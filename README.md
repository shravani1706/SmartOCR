🧠 SmartOCR

SmartOCR is an AI-powered tool that restores and enhances text from historical or faded documents using Tesseract OCR and TextBlob.
It provides a simple Gradio web interface for image upload, OCR extraction, and AI-based text correction.

🚀 Features

🖼️ Image preprocessing (grayscale conversion)

🔍 OCR text extraction using Tesseract

🤖 AI-based text correction with TextBlob

📊 Accuracy comparison using Levenshtein distance

🌐 Supports English and Hindi documents

💻 Interactive UI built with Gradio

⚙️ Setup
git clone https://github.com/yourusername/SmartOCR.git
cd SmartOCR
python -m venv venv
venv\Scripts\activate    # or source venv/bin/activate
pip install -r requirements.txt
python doc-restore.py


Make sure Tesseract OCR is installed and available in your system PATH.
To add Hindi language support, download hin.traineddata into
C:\Program Files\Tesseract-OCR\tessdata\

📷 Usage

Upload a document image.

Select the document language (English/Hindi).

Click Process Image to extract and enhance text.

View OCR text, corrected output, and accuracy metrics.

🧑‍💻 Tech Stack

Python, Gradio, OpenCV, Tesseract OCR, TextBlob, RapidFuzz