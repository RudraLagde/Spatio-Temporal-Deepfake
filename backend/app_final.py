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
from model import DeepfakeDetector

# Import CORS after creating the app
from flask_cors import CORS

# Configure logging
logging.basicConfig(level=logging.DEBUG)  # Changed to DEBUG for more detailed logs
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Removed specific origin restriction to ensure frontend can connect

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

try:
    # Load the model architecture
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Construct the path to the model file relative to this script
    model_path = os.path.join(os.path.dirname(__file__), "..", "model", "best_model.pth")
    logger.info(f"Loading model from: {model_path}")

    # Create an instance of the correct model with matching architecture
    model = DeepfakeDetector(
        num_frames=NUM_FRAMES, 
        global_dim=1024, 
        region_dim=128, 
        num_heads=8, 
        transformer_layers=4
    ).to(device)

    # Load the state dict with strict=True since the architecture now matches
    model.load_state_dict(torch.load(model_path, map_location=device), strict=True)
    model.eval()
    logger.info(f"Model loaded successfully on {device}")
    
    # Initialize face detector
    mtcnn = MTCNN(keep_all=False, post_process=False, device=device, min_face_size=40)
    logger.info("Face detector initialized")

except Exception as e:
    logger.error(f"Error initializing model or face detector: {str(e)}")
    raise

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

    if len(landmarks) < 5:
        logger.warning("Not enough landmarks detected")
        return None, None, None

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
    logger.info(f"Starting video preprocessing for: {video_path}")
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_count = 0
    
    while cap.isOpened() and len(frames) < NUM_FRAMES * 2:  # Read extra frames to have options
        ret, frame = cap.read()
        if not ret: 
            logger.info(f"End of video reached at frame {frame_count}")
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
        frame_count += 1
    cap.release()

    logger.info(f"Total frames read: {len(frames)}")

    if not frames:
        logger.error("No frames extracted from video")
        return None

    # Detect faces in the frames
    logger.info("Starting face detection...")
    try:
        boxes, _, landmarks = mtcnn.detect(frames, landmarks=True)
        logger.info(f"Face detection completed. Found landmarks for {len([b for b in boxes if b is not None])} out of {len(frames)} frames")
    except Exception as e:
        logger.error(f"Error during face detection: {str(e)}")
        return None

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
            
            patches = get_patches(frame, lms[0])
            if patches[0] is None:  # Error in patch extraction
                continue
                
            eye, nose, mouth = patches
            
            to_tensor = lambda img: torch.from_numpy(img.transpose((2, 0, 1)))
            
            face_frames.append(to_tensor(face))
            eye_patches.append(to_tensor(cv2.resize(eye, (PATCH_SIZE, PATCH_SIZE))))
            nose_patches.append(to_tensor(cv2.resize(nose, (PATCH_SIZE, PATCH_SIZE))))
            mouth_patches.append(to_tensor(cv2.resize(mouth, (PATCH_SIZE, PATCH_SIZE))))

            if len(face_frames) == NUM_FRAMES:
                logger.info(f"Successfully extracted {NUM_FRAMES} frames with faces/patches")
                # Found a complete clip, pack it and return
                data_dict = {
                    'full_face': torch.stack(face_frames),
                    'eye_patch': torch.stack(eye_patches),
                    'nose_patch': torch.stack(nose_patches),
                    'mouth_patch': torch.stack(mouth_patches),
                }
                return data_dict
    
    logger.warning(f"Could not extract enough frames. Only got {len(face_frames)} frames out of required {NUM_FRAMES}")
    return None  # No complete clip found

@app.route('/api/detect-deepfake', methods=['POST'])
def detect_deepfake():
    logger.info("Received deepfake detection request")
    try:
        if 'video' not in request.files:
            logger.error("No video file provided in request")
            return jsonify({'error': 'No video file provided'}), 400
        
        file = request.files['video']
        
        if file.filename == '':
            logger.error("No file selected")
            return jsonify({'error': 'No video file selected'}), 400
        
        if not allowed_file(file.filename):
            logger.error(f"Invalid file type: {file.filename}")
            return jsonify({'error': 'Invalid file type. Please upload MP4, MOV, AVI, MKV, or WebM files only.'}), 400
        
        # Secure the filename
        filename = secure_filename(file.filename)
        unique_filename = f"{uuid.uuid4()}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        
        logger.info(f"Saving uploaded file to: {filepath}")
        
        # Save the file
        file.save(filepath)
        
        # Preprocess the video
        logger.info(f"Processing video: {filepath}")
        clip_data = preprocess_video(filepath)
        
        if clip_data is None:
            logger.error("Could not preprocess video - no face/clip found")
            # Clean up the uploaded file
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({'error': 'Could not find a face or extract a full clip from the video.'}), 400

        logger.info("Starting model inference...")
        # Prepare batch for model (like dataset.py) ---
        batch = {}
        for key, tensor in clip_data.items():
            # Convert uint8 to float32, normalize, and add batch dimension
            batch[key] = (tensor.float() / 255.0).to(device).unsqueeze(0)

        # Get prediction
        logger.info(f"Batch shapes - full_face: {batch['full_face'].shape}, eye_patch: {batch['eye_patch'].shape}, nose_patch: {batch['nose_patch'].shape}, mouth_patch: {batch['mouth_patch'].shape}")
        
        with torch.no_grad():
            output = model(
                batch['full_face'],
                batch['eye_patch'],
                batch['nose_patch'],
                batch['mouth_patch']
            ).squeeze()
            probability = torch.sigmoid(output).item()  # Get probability

        logger.info(f"Model output: {output.item()}, Sigmoid probability: {probability}")

        # Clean up the uploaded file after processing
        if os.path.exists(filepath):
            os.remove(filepath)

        # Remember: 1.0 = REAL, 0.0 = FAKE
        result = 'real' if probability > 0.5 else 'fake'
        confidence = probability if result == 'real' else (1 - probability)
        
        logger.info(f"Final prediction: {result}, Confidence: {confidence * 100:.2f}%")
        
        return jsonify({
            'result': result,
            'confidence': round(confidence, 4)
        })
        
    except Exception as e:
        logger.error(f"Error processing video: {str(e)}", exc_info=True)  # Include traceback
        # Clean up the uploaded file if it still exists
        if 'filepath' in locals() and os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({'error': f'Error processing video: {str(e)}'}), 500


@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy'}), 200


if __name__ == '__main__':
    logger.info("Starting Flask app on 0.0.0.0:8000")
    app.run(debug=True, host='0.0.0.0', port=8000)