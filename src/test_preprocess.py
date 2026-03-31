# src/preprocess.py

import torch
import cv2
from facenet_pytorch import MTCNN
import os
import glob
import json
from tqdm import tqdm
import argparse
import numpy as np
import random

# --- Configuration ---
NUM_FRAMES = 32  # Number of frames per clip
IMG_SIZE = 224   # Image size for the main face
PATCH_SIZE = 64  # Image size for eyes/nose/mouth patches

def get_patches(frame, landmarks):
    """Crops eye, nose, and mouth patches from a frame using landmarks."""
    # landmarks shape is [5, 2] for [left_eye, right_eye, nose, left_mouth, right_mouth]
    
    def crop_patch(center, size=PATCH_SIZE):
        x_start = int(center[0] - size // 2)
        y_start = int(center[1] - size // 2)
        patch = frame[y_start:y_start+size, x_start:x_start+size]
        if patch.shape[0] != size or patch.shape[1] != size:
            # Fallback to resize if crop is out of bounds
            patch = cv2.resize(frame, (size, size))
        return patch

    left_eye_center = landmarks[0]
    right_eye_center = landmarks[1]
    nose_center = landmarks[2]
    mouth_center = (landmarks[3] + landmarks[4]) / 2

    # A single eye patch (center of both) is often more stable
    eye_patch = crop_patch((left_eye_center + right_eye_center) / 2)
    nose_patch = crop_patch(nose_center)
    mouth_patch = crop_patch(mouth_center)
    
    return eye_patch, nose_patch, mouth_patch

def process_video(video_path, output_dir_real, output_dir_fake, label, mtcnn):
    video_name = os.path.basename(video_path).split('.')[0]
    
    # Set the correct output folder based on the label
    output_dir = output_dir_fake if label == "FAKE" else output_dir_real
    
    cap = cv2.VideoCapture(video_path)
    
    frames = []
    while cap.isOpened() and len(frames) < NUM_FRAMES * 5: # Read extra frames
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()

    if not frames:
        return

    # Detect faces in a batch
    boxes, _, landmarks = mtcnn.detect(frames, landmarks=True)

    face_frames, eye_patches, nose_patches, mouth_patches = [], [], [], []
    
    frames_processed = 0
    for i, (frame, box, lms) in enumerate(zip(frames, boxes, landmarks)):
        if box is None:
            continue
        
        # --- FIX 1: Add [0] to fix TypeError ---
        x1, y1, x2, y2 = [int(b) for b in box[0]]
        face = frame[y1:y2, x1:x2]
        if face.size == 0: continue
        face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
        
        # --- FIX 2: Add [0] to fix TypeError ---
        eye, nose, mouth = get_patches(frame, lms[0])
        
        # --- FIX 3: Change to_tensor to save as uint8 ---
        # No normalization, just convert to tensor with type uint8
        to_tensor = lambda img: torch.from_numpy(img.transpose((2, 0, 1))).to(torch.uint8)
        
        face_frames.append(to_tensor(face))
        eye_patches.append(to_tensor(cv2.resize(eye, (PATCH_SIZE, PATCH_SIZE))))
        nose_patches.append(to_tensor(cv2.resize(nose, (PATCH_SIZE, PATCH_SIZE))))
        mouth_patches.append(to_tensor(cv2.resize(mouth, (PATCH_SIZE, PATCH_SIZE))))

        # If we have a full clip, save it
        if len(face_frames) == NUM_FRAMES:
            data_dict = {
                'full_face': torch.stack(face_frames),
                'eye_patch': torch.stack(eye_patches),
                'nose_patch': torch.stack(nose_patches),
                'mouth_patch': torch.stack(mouth_patches),
            }
            # Save clip
            clip_name = f"{video_name}_clip{frames_processed // NUM_FRAMES}.pt"
            torch.save(data_dict, os.path.join(output_dir, clip_name))
            
            # --- FIX 4: Speed up Celeb-DF processing ---
            # If we are processing celebdf, stop after 1 clip.
            if "celebdf" in output_dir:
                 break
            # --- End of Fix 4 ---

            # Reset for the next clip (this part only runs for DFDC now)
            face_frames, eye_patches, nose_patches, mouth_patches = [], [], [], []
            frames_processed += NUM_FRAMES


def preprocess_dfdc(data_path, output_path, mtcnn):
    output_real = os.path.join(output_path, 'real')
    output_fake = os.path.join(output_path, 'fake')
    os.makedirs(output_real, exist_ok=True)
    os.makedirs(output_fake, exist_ok=True)

    video_folders = glob.glob(os.path.join(data_path, 'dfdc_train_*'))
    
    for folder in video_folders:
        metadata_path = os.path.join(folder, 'metadata.json')
        if not os.path.exists(metadata_path):
            print(f"Warning: No metadata.json in {folder}")
            continue
            
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
            
        print(f"Processing {len(metadata)} videos from {folder}...")
        for video_name, info in tqdm(metadata.items()):
            video_path = os.path.join(folder, video_name)
            if not os.path.exists(video_path):
                continue
            
            label = info['label'] # "REAL" or "FAKE"
            process_video(video_path, output_real, output_fake, label, mtcnn)

def preprocess_celebdf(data_path, output_path, mtcnn):
    output_real = os.path.join(output_path, 'real')
    output_fake = os.path.join(output_path, 'fake')
    os.makedirs(output_real, exist_ok=True)
    os.makedirs(output_fake, exist_ok=True)
    
    # Process REAL videos
    real_videos = glob.glob(os.path.join(data_path, 'Celeb-real', '*.mp4'))
    print(f"Processing {len(real_videos)} REAL Celeb-DF videos...")
    for video_path in tqdm(real_videos):
        process_video(video_path, output_real, output_fake, "REAL", mtcnn)
        
    # Process FAKE videos
    fake_videos = glob.glob(os.path.join(data_path, 'Celeb-synthesis', '*.mp4'))
    print(f"Processing {len(fake_videos)} FAKE Celeb-DF videos...")
    for video_path in tqdm(fake_videos):
        process_video(video_path, output_real, output_fake, "FAKE", mtcnn)

def main():
    parser = argparse.ArgumentParser(description="Preprocess deepfake videos.")
    parser.add_argument("--dataset_type", type=str, required=True, choices=['dfdc', 'celebdf'], help="Type of dataset to process.")
    parser.add_argument("--data_path", type=str, required=True, help="Path to the raw video dataset root (e.g., data/dfdc or data/celeb_df).")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save the processed .pt files (e.g., preprocessed_data/dfdc_train).")
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    mtcnn = MTCNN(keep_all=False, post_process=False, device=device, min_face_size=40)

    if args.dataset_type == 'dfdc':
        preprocess_dfdc(args.data_path, args.output_path, mtcnn)
    elif args.dataset_type == 'celebdf':
        preprocess_celebdf(args.data_path, args.output_path, mtcnn)

if __name__ == '__main__':
    main()