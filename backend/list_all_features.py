# list_all_features.py (in backend folder)
import os

base_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(base_dir)
features_dir = os.path.join(project_root, "lstm", "features")

if os.path.exists(features_dir):
    files = sorted([f for f in os.listdir(features_dir) if f.endswith('.npy')])
    
    print(f"Found {len(files)} total files:\n")
    
    # Group by keyword
    assault = [f for f in files if 'assault' in f.lower() or 'fight' in f.lower()]
    normal = [f for f in files if 'normal' in f.lower()]
    explosion = [f for f in files if 'explosion' in f.lower()]
    theft = [f for f in files if 'theft' in f.lower() or 'robbery' in f.lower()]
    other = [f for f in files if f not in assault + normal + explosion + theft]
    
    print(f"Assault/Fight: {len(assault)}")
    for f in assault[:10]:  # Show first 10
        print(f"  - {f}")
    if len(assault) > 10:
        print(f"  ... and {len(assault) - 10} more")
    
    print(f"\nNormal: {len(normal)}")
    for f in normal[:10]:
        print(f"  - {f}")
    
    print(f"\nExplosion: {len(explosion)}")
    for f in explosion[:10]:
        print(f"  - {f}")
    
    print(f"\nTheft: {len(theft)}")
    for f in theft[:10]:
        print(f"  - {f}")
    
    print(f"\nOther: {len(other)}")
    for f in other[:10]:
        print(f"  - {f}")