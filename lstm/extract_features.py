import cv2
import torch
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
import os


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
resnet = models.resnet50(pretrained=True)
resnet = torch.nn.Sequential(*list(resnet.children())[:-1])  # remove final classifier
resnet.to(device)
resnet.eval()


transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


def extract_features_from_video(video_path):
    cap = cv2.VideoCapture(video_path)
    features = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Preprocess frame
        img_tensor = transform(frame).unsqueeze(0).to(device)

        # Get CNN features
        with torch.no_grad():
            feat = resnet(img_tensor)
        feat = feat.view(-1).cpu().numpy()   # flatten

        features.append(feat)

    cap.release()
    features = np.array(features)  # shape: (num_frames, feature_dim)
    return features


video_folder = "vids"    # videos folder
output_folder = "features"
os.makedirs(output_folder, exist_ok=True)

for video_file in os.listdir(video_folder):
    if video_file.endswith(".mp4"):   # or .avi
        video_path = os.path.join(video_folder, video_file)
        print(f"Processing {video_file}...")

        feats = extract_features_from_video(video_path)

        # Save features as .npy
        save_path = os.path.join(output_folder, video_file.replace(".mp4", ".npy"))
        np.save(save_path, feats)

        print(f"Saved features to {save_path}")
