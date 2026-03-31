import torch
import torch.nn as nn
import cv2
from facenet_pytorch import MTCNN
import argparse
import numpy as np

from model import DeepfakeDetector

NUM_FRAMES = 32
IMG_SIZE = 224
PATCH_SIZE = 64

def get_patches(frame, landmarks):
    def crop_patch(center, size=PATCH_SIZE):
        x_start = int(center[0] - size // 2)
        y_start = int(center[1] - size // 2)
        patch = frame[y_start:y_start+size, x_start:x_start+size]
        if patch.shape[0] != size or patch.shape[1] != size:
            patch = cv2.resize(frame, (size, size))
        return patch

    left_eye_center = landmarks[0]
    right_eye_center = landmarks[1]
    nose_center = landmarks[2]
    mouth_center = (landmarks[3] + landmarks[4]) / 2

    eye_patch = crop_patch((left_eye_center + right_eye_center) / 2)
    nose_patch = crop_patch(nose_center)
    mouth_patch = crop_patch(mouth_center)
    return eye_patch, nose_patch, mouth_patch

def preprocess_video(video_path, mtcnn):
    """Extracts a single clip from a video file."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    while cap.isOpened() and len(frames) < NUM_FRAMES * 2: # Read extra
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()

    if not frames:
        return None

    boxes, _, landmarks = mtcnn.detect(frames, landmarks=True)

    face_frames, eye_patches, nose_patches, mouth_patches = [], [], [], []
    
    for i, (frame, box, lms) in enumerate(zip(frames, boxes, landmarks)):
        if box is None: continue
        x1, y1, x2, y2 = [int(b) for b in box[0]]
        face = frame[y1:y2, x1:x2]
        if face.size == 0: continue
        face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
        
        eye, nose, mouth = get_patches(frame, lms[0])
        
        to_tensor = lambda img: torch.from_numpy(img.transpose((2, 0, 1)))
        
        face_frames.append(to_tensor(face))
        eye_patches.append(to_tensor(cv2.resize(eye, (PATCH_SIZE, PATCH_SIZE))))
        nose_patches.append(to_tensor(cv2.resize(nose, (PATCH_SIZE, PATCH_SIZE))))
        mouth_patches.append(to_tensor(cv2.resize(mouth, (PATCH_SIZE, PATCH_SIZE))))

        if len(face_frames) == NUM_FRAMES:
            # Found a clip, pack it and return
            data_dict = {
                'full_face': torch.stack(face_frames),
                'eye_patch': torch.stack(eye_patches),
                'nose_patch': torch.stack(nose_patches),
                'mouth_patch': torch.stack(mouth_patches),
            }
            return data_dict
            
    return None # No clip found

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- 1. Load Face Detector ---
    mtcnn = MTCNN(keep_all=False, post_process=False, device=device, min_face_size=40)
    
    # --- 2. Load Deepfake Model ---
    model = DeepfakeDetector(num_frames=NUM_FRAMES).to(device)
    model.load_state_dict(torch.load(args.checkpoint_path))
    model.eval()
    print("Model loaded.")

    # --- 3. Preprocess the single video ---
    print(f"Processing video: {args.video_path}...")
    clip_data = preprocess_video(args.video_path, mtcnn)
    
    if clip_data is None:
        print("Could not find a face or extract a full clip from the video.")
        return

    # --- 4. Prepare batch for model (like dataset.py) ---
    batch = {}
    for key, tensor in clip_data.items():
        # Convert uint8 to float32, normalize, and add batch dimension
        batch[key] = (tensor.float() / 255.0).to(device).unsqueeze(0)

    # --- 5. Get Prediction ---
    with torch.no_grad():
        output = model(**batch).squeeze()
        probability = torch.sigmoid(output).item() # Get probability

    # --- 6. Show Result ---
    # Remember: 1.0 = REAL, 0.0 = FAKE
    if probability > 0.5:
        print(f"\n=================================")
        print(f"  PREDICTION: REAL")
        print(f"  Confidence: {probability * 100:.2f}%")
        print(f"=================================")
    else:
        print(f"\n=================================")
        print(f"  PREDICTION: FAKE")
        print(f"  Confidence: {(1 - probability) * 100:.2f}%")
        print(f"=================================")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Test a single video for deepfake.")
    parser.add_argument("--video_path", type=str, required=True, help="Path to the video file to test.")
    parser.add_argument("--checkpoint_path", type=str, default="checkpoints/best_model.pth", help="Path to the saved model checkpoint.")
    args = parser.parse_args()
    
    main(args)