# Deepfake Detection Web Application

A full-stack web application for detecting deepfakes in videos, built with a React + TypeScript frontend and FastAPI backend.

![React](https://img.shields.io/badge/React-18-61dafb?logo=react)
![TypeScript](https://img.shields.io/badge/TypeScript-5-3178c6?logo=typescript)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi)
![PyTorch](https://img.shields.io/badge/PyTorch-2-ee4c2c?logo=pytorch)
![TailwindCSS](https://img.shields.io/badge/TailwindCSS-3-38bdf8?logo=tailwindcss)

## Features

- 🎥 Upload and analyze videos for deepfake detection
- 🤖 Dual-branch spatial encoder with temporal transformer architecture
- 🎯 Region-based attention on facial features (eyes, nose, mouth)
- 📊 Real-time detection results with confidence scores
- 🔒 Automatic deletion of uploaded videos after processing
- 📱 Responsive UI with modern design

## Project Structure

```
web_app/
├── backend/                 # FastAPI backend API
│   ├── main.py             # Main FastAPI application
│   ├── model.py            # PyTorch model definition
│   ├── inspect_model.py    # Model inspection script
│   ├── test_model.py       # Model testing script
│   ├── requirements.txt    # Python dependencies
│   └── uploads/            # Temporary video uploads (created automatically)
├── src/
│   ├── pages/Upload.tsx    # Upload page with deepfake detection UI
│   ├── services/api.ts     # API service for backend communication
│   └── ...                 # Other frontend files
├── model/
│   └── best_model.pth      # Pre-trained deepfake detection model
└── ...                     # Other frontend files
```

## Setup Instructions

### Prerequisites

- **Node.js** 18+ or **Bun** 1.0+
- **Python** 3.9+
- **pip** or **uv**

### Backend Setup

1. Navigate to the backend directory:
   ```bash
   cd backend
   ```

2. Create a virtual environment (recommended):
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Ensure the model file `best_model.pth` is in the `../model/` directory

### Frontend Setup

1. Navigate to the project root:
   ```bash
   cd web_app
   ```

2. Install dependencies:
   ```bash
   # Using npm
   npm install

   # Or using Bun
   bun install
   ```

3. Create/update `.env` file with API URL:
   ```env
   VITE_API_URL=http://localhost:8000
   ```

## Running the Application

### Method 1: Using the Start Script (Recommended)

Run the start script to launch both servers simultaneously:

```bash
node start-dev.js
```

### Method 2: Manual Startup

#### Step 1: Start the Backend Server

In a terminal, navigate to the backend directory and start FastAPI:

```bash
cd backend
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000` with interactive docs at `http://localhost:8000/docs`

#### Step 2: Start the Frontend Server

In a **new terminal**, navigate to the project root and start the dev server:

```bash
# Using npm
npm run dev

# Or using Bun
bun run dev
```

The frontend will be available at `http://localhost:5173`

#### Step 3: Use the Application

1. Open your browser and go to `http://localhost:5173`
2. Navigate to the Upload page
3. Upload a video file (MP4, MOV, AVI, MKV, or WebM)
4. The system will process the video and return the deepfake detection result

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/detect-deepfake` | POST | Upload and analyze a video for deepfakes |
| `/health` | GET | Health check endpoint |
| `/docs` | GET | Interactive API documentation (Swagger UI) |
| `/redoc` | GET | Alternative API documentation (ReDoc) |

## Model Architecture

The deepfake detection model uses:

- **Dual-Branch Spatial Encoder** - Processes RGB and frequency domains
- **Temporal Transformer** - Detects motion inconsistencies across frames
- **Region-Based Attention** - Focuses on eyes, nose, and mouth patches
- **Face Detection** - Powered by MTCNN

## File Upload Limits

- **Maximum file size:** 500MB
- **Supported formats:** MP4, MOV, AVI, MKV, WebM
- Videos are automatically deleted after processing

## Tech Stack

### Frontend

- React 18 with TypeScript
- Vite
- Tailwind CSS
- shadcn/ui components
- Axios
- React Router

### Backend

- FastAPI 0.115+
- Uvicorn ASGI server
- PyTorch with TorchVision
- OpenCV
- FaceNet-PyTorch
- NumPy

## Troubleshooting

| Problem | Solution |
|---------|----------|
| "Error occurred during analysis" | Check backend is running on port 8000; Verify `.env` contains `VITE_API_URL=http://localhost:8000`; Check browser console (F12) for errors |
| Can't connect to backend | Verify both servers are running; Check firewall settings for ports 8000 and 5173; Ensure CORS allows frontend origin |
| Video processing never completes | Check backend logs; Ensure video is under 500MB; Verify video format is supported |
| Backend server fails to start | Run `pip install -r requirements.txt`; Ensure `best_model.pth` exists in `../model/` |
| Frontend fails to start | Clear cache and reinstall: `rm -rf node_modules && npm install` |

## License

This project is part of a Final Year Project.

## Acknowledgments

Built with modern web technologies for efficient deepfake detection in video content.