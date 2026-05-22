# test_paths.py
import os

# Where is this script?
script_dir = os.path.dirname(os.path.abspath(__file__))
print(f"Script location: {script_dir}")

# Go up to project root
project_root = os.path.dirname(script_dir)
print(f"Project root: {project_root}")

# Check lstm/features
features_dir = os.path.join(project_root, "lstm", "features")
print(f"\nFeatures directory: {features_dir}")
print(f"Exists: {os.path.exists(features_dir)}")

if os.path.exists(features_dir):
    files = [f for f in os.listdir(features_dir) if f.endswith('.npy')]
    print(f"\nFound {len(files)} .npy files:")
    for f in files[:5]:
        print(f"  - {f}")
        full_path = os.path.join(features_dir, f)
        print(f"    Full path: {full_path}")
        print(f"    Exists: {os.path.exists(full_path)}")
else:
    print("\n❌ Features directory not found!")
    print(f"Contents of project root:")
    print(os.listdir(project_root))