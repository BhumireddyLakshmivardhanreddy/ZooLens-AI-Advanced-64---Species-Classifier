# ZooLens AI | Advanced 64-Species Classifier

ZooLens AI is a modern web application that leverages a state-of-the-art Deep Learning model to identify and classify 64 different wild animal species with high accuracy. Built with a responsive, glassmorphism UI, a FastAPI backend, and PyTorch for inference.

## Features
- **Intelligent Classification**: Neural network classification of 64 wild animal species.
- **Robust Non-Animal Detection**: Automatically filters out non-animal images (e.g., screenshots, cars, random objects) using ImageNet priors.
- **Modern User Interface**: Drag & drop support with dynamic CSS animations and glassmorphism styling.
- **History Tracking**: Keeps a visual history of recently classified images.
- **FastAPI Backend**: High-performance asynchronous backend with CORS enabled for seamless frontend integration.

## Architecture
- **Frontend**: Vanilla HTML/CSS/JS (Lightweight, no framework bloat)
- **Backend**: Python, FastAPI, Uvicorn, Pillow
- **Machine Learning**: PyTorch, Torchvision (MobileNet V3 / ResNet)

## Installation & Setup

### Prerequisites
- Python 3.8+

### Backend Setup
1. Navigate to the `backend` directory:
   ```bash
   cd backend
   ```
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the backend server:
   ```bash
   python app.py
   ```
   The API will be available at `http://127.0.0.1:8000`.

### Frontend Setup
1. Navigate to the `frontend` directory.
2. Simply open `index.html` in your favorite browser, or serve it using a lightweight HTTP server:
   ```bash
   python -m http.server 3000
   ```
3. Ensure the backend is running so the frontend can communicate with the API.

## Project Structure
- `backend/` - Contains the FastAPI server, inference logic, and image upload handling.
- `frontend/` - Contains the UI (HTML, CSS, JS).
- `model/` - Contains model training scripts and the 64-species mapping file.

## License
MIT License
