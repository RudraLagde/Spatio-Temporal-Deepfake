import os
import uuid
import logging
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
import torch.nn as nn
import cv2
from facenet_pytorch import MTCNN
import numpy as np
from model import DeepfakeDetector
from typing import Optional
import tempfile

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Deepfake Detection API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'mp4', 'mov', 'avi', 'mkv', 'webm'}
MAX_FILE_SIZE = 500 * 1024 * 1024  # 500MB max file size

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Model configuration
NUM_FRAMES = 32
IMG_SIZE = 224
PATCH_SIZE = 64

# Load the model architecture
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Construct the path to the model file relative to this script
model_path = os.path.join(os.path.dirname(__file__), "..", "model", "best_model.pth")

# Create an instance of the correct model with matching architecture
model = DeepfakeDetector(
    num_frames=NUM_FRAMES,
    global_dim=1024,
    region_dim=128,
    num_heads=8,
    transformer_layers=4  # Based on the state dict inspection
).to(device)

# Load the state dict with strict=True since the architecture now matches
model.load_state_dict(torch.load(model_path, map_location=device), strict=True)
model.eval()
logger.info(f"Model loaded on {device}")

# Initialize face detector
mtcnn = MTCNN(keep_all=False, post_process=False, device=device, min_face_size=40)

class DetectionResponse(BaseModel):
    result: str
    confidence: float

def allowed_file(filename: str) -> bool:
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_patches(frame, landmarks):
    def crop_patch(center, size=PATCH_SIZE):
        x_start = int(center[0] - size // 2)
        y_start = int(center[1] - size // 2)
        patch = frame[y_start:y_start+size, x_start:x_start+size]
        if patch.shape[0] != size or patch.shape[1] != size:
            patch = cv2.resize(patch, (size, size))
        return patch

    left_eye_center = landmarks[0]
    right_eye_center = landmarks[1]
    nose_center = landmarks[2]
    mouth_center = (landmarks[3] + landmarks[4]) / 2

    eye_patch = crop_patch((left_eye_center + right_eye_center) / 2)
    nose_patch = crop_patch(nose_center)
    mouth_patch = crop_patch(mouth_center)
    return eye_patch, nose_patch, mouth_patch

def preprocess_video(video_path: str):
    """Extracts a single clip from a video file."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_count = 0

    while cap.isOpened() and len(frames) < NUM_FRAMES * 2:  # Read extra frames to have options
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
        frame_count += 1
    cap.release()

    if not frames:
        return None

    # Detect faces in the frames
    boxes, _, landmarks = mtcnn.detect(frames, landmarks=True)

    face_frames, eye_patches, nose_patches, mouth_patches = [], [], [], []

    for i, (frame, box, lms) in enumerate(zip(frames, boxes, landmarks)):
        if box is None or lms is None:
            continue
        # Use the first detection (if multiple faces are detected)
        if len(box) > 0:
            x1, y1, x2, y2 = [int(b) for b in box[0]]
            # Ensure coordinates are within frame bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)

            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                continue
            face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))

            eye, nose, mouth = get_patches(frame, lms[0])

            to_tensor = lambda img: torch.from_numpy(img.transpose((2, 0, 1)))

            face_frames.append(to_tensor(face))
            eye_patches.append(to_tensor(cv2.resize(eye, (PATCH_SIZE, PATCH_SIZE))))
            nose_patches.append(to_tensor(cv2.resize(nose, (PATCH_SIZE, PATCH_SIZE))))
            mouth_patches.append(to_tensor(cv2.resize(mouth, (PATCH_SIZE, PATCH_SIZE))))

            if len(face_frames) == NUM_FRAMES:
                # Found a complete clip, pack it and return
                data_dict = {
                    'full_face': torch.stack(face_frames),
                    'eye_patch': torch.stack(eye_patches),
                    'nose_patch': torch.stack(nose_patches),
                    'mouth_patch': torch.stack(mouth_patches),
                }
                return data_dict

    return None  # No complete clip found


@app.post("/api/detect-deepfake", response_model=DetectionResponse)
async def detect_deepfake(video: UploadFile = File(...)):
    try:
        # Validate file type
        if not video.filename:
            raise HTTPException(status_code=400, detail="No video file provided")
            
        if not allowed_file(video.filename):
            raise HTTPException(status_code=400, detail="Invalid file type. Please upload MP4, MOV, AVI, MKV, or WebM files only.")

        # Create a temporary file to save the uploaded video
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(video.filename)[1]) as temp_file:
            content = await video.read()
            temp_file.write(content)
            temp_file_path = temp_file.name

        try:
            # Preprocess the video
            logger.info(f"Processing video: {temp_file_path}")
            clip_data = preprocess_video(temp_file_path)

            if clip_data is None:
                # Clean up the temporary file
                os.unlink(temp_file_path)
                raise HTTPException(status_code=400, detail="Could not find a face or extract a full clip from the video.")

            # Prepare batch for model (like dataset.py) ---
            batch = {}
            for key, tensor in clip_data.items():
                # Convert uint8 to float32, normalize, and add batch dimension
                batch[key] = (tensor.float() / 255.0).to(device).unsqueeze(0)

            # Get prediction
            with torch.no_grad():
                output = model(
                    batch['full_face'],
                    batch['eye_patch'],
                    batch['nose_patch'],
                    batch['mouth_patch']
                ).squeeze()
                probability = torch.sigmoid(output).item()  # Get probability

            # Clean up the temporary file after processing
            os.unlink(temp_file_path)

            # Remember: 1.0 = REAL, 0.0 = FAKE
            result = 'real' if probability > 0.5 else 'fake'
            confidence = probability if result == 'real' else (1 - probability)

            logger.info(f"Prediction: {result}, Confidence: {confidence * 100:.2f}%")

            return DetectionResponse(
                result=result,
                confidence=round(confidence, 4)
            )
        
        except Exception as e:
            # Ensure cleanup happens even if processing fails
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
            raise e

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing video: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing video: {str(e)}")


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)