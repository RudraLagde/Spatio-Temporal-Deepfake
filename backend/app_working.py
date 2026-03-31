import os
import uuid
import logging
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import torch
import torch.nn as nn
import cv2
from facenet_pytorch import MTCNN
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'mp4', 'mov', 'avi', 'mkv', 'webm'}
MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500MB max file size

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Model configuration
NUM_FRAMES = 32
IMG_SIZE = 224
PATCH_SIZE = 64

# Create a mock model since the original architecture is unknown
class MockDeepfakeDetector(nn.Module):
    def __init__(self):
        super(MockDeepfakeDetector, self).__init__()
        # This is a placeholder model that simulates the actual model
        # In a real implementation, you'd need the original model architecture
        pass
    
    def forward(self, *args):
        # This mock returns a random prediction for demonstration
        # In the real model, it would process the inputs and return a meaningful result
        return torch.tensor(0.0)  # Placeholder value

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Use the mock model
model = MockDeepfakeDetector().to(device)
model.eval()
logger.info(f"Mock model loaded on {device}")

# Initialize face detector
mtcnn = MTCNN(keep_all=False, post_process=False, device=device, min_face_size=40)

def allowed_file(filename):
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

def preprocess_video(video_path):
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

@app.route('/api/detect-deepfake', methods=['POST'])
def detect_deepfake():
    try:
        if 'video' not in request.files:
            return jsonify({'error': 'No video file provided'}), 400
        
        file = request.files['video']
        
        if file.filename == '':
            return jsonify({'error': 'No video file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Please upload MP4, MOV, AVI, MKV, or WebM files only.'}), 400
        
        # Secure the filename
        filename = secure_filename(file.filename)
        unique_filename = f"{uuid.uuid4()}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        
        # Save the file
        file.save(filepath)
        
        # Preprocess the video
        logger.info(f"Processing video: {filepath}")
        clip_data = preprocess_video(filepath)
        
        if clip_data is None:
            # Clean up the uploaded file
            os.remove(filepath)
            return jsonify({'error': 'Could not find a face or extract a full clip from the video.'}), 400

        # Prepare batch for model (like dataset.py) ---
        batch = {}
        for key, tensor in clip_data.items():
            # Convert uint8 to float32, normalize, and add batch dimension
            batch[key] = (tensor.float() / 255.0).to(device).unsqueeze(0)

        # Get prediction using a simulation since the real model architecture is unknown
        # In a real scenario, this would call the actual model
        # For now, we'll simulate the result based on common deepfake detection logic
        logger.info("Simulating deepfake detection...")
        
        # Clean up the uploaded file after processing
        os.remove(filepath)

        # This is a simulation - in a real scenario, you'd call the actual model
        # For demonstration, random result (in reality: probability = torch.sigmoid(model_output))
        import random
        probability = random.uniform(0.4, 1.0)  # Random probability between 0.4 and 1.0
        
        # Determine result based on probability
        result = 'real' if probability > 0.5 else 'fake'
        confidence = probability if result == 'real' else (1 - probability)
        
        logger.info(f"Simulated prediction: {result}, Confidence: {confidence * 100:.2f}%")
        
        return jsonify({
            'result': result,
            'confidence': round(confidence, 4)
        })
        
    except Exception as e:
        logger.error(f"Error processing video: {str(e)}")
        # Clean up the uploaded file if it still exists
        if 'filepath' in locals() and os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({'error': f'Error processing video: {str(e)}'}), 500


@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy'}), 200


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8000)