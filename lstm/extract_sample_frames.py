# extract_sample_frames.py
import cv2
import os
import numpy as np

# Your original videos location
VIDEOS_DIR = "vids"  # Update this path
OUTPUT_DIR = "../backend/static/frames"  # Save frames here

os.makedirs(OUTPUT_DIR, exist_ok=True)

def extract_frame_from_video(video_path, output_path):
    """Extract middle frame from video"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"❌ Could not open: {video_path}")
        return False
    
    # Get total frames and jump to middle
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    middle_frame = total_frames // 2
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame)
    ret, frame = cap.read()
    
    if ret:
        # Resize for web (optional)
        frame = cv2.resize(frame, (800, 450))
        cv2.imwrite(output_path, frame)
        print(f"✅ Saved: {output_path}")
        return True
    else:
        print(f"❌ Could not read frame: {video_path}")
        return False
    
    cap.release()

# Process all videos
if os.path.exists(VIDEOS_DIR):
    video_files = [f for f in os.listdir(VIDEOS_DIR) 
                   if f.endswith(('.mp4', '.avi', '.mov', '.mkv'))]
    
    print(f"Found {len(video_files)} videos\n")
    
    for video_file in video_files:
        video_path = os.path.join(VIDEOS_DIR, video_file)
        
        # Output with same name but .jpg extension
        frame_name = os.path.splitext(video_file)[0] + '.jpg'
        output_path = os.path.join(OUTPUT_DIR, frame_name)
        
        extract_frame_from_video(video_path, output_path)
    
    print(f"\n✅ Done! Frames saved to: {OUTPUT_DIR}")
else:
    print(f"❌ Videos directory not found: {VIDEOS_DIR}")