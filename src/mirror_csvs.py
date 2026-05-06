import os
import shutil

# --- CONFIGURATION ---
# The root folder where your experiment results are stored
SOURCE_ROOT = "/workspace/data/VLNAgent" 
# The new folder that will mirror the structure
DESTINATION_ROOT = "/workspace/data/Backup"

def mirror_csv_structure():
    # Ensure the backup root exists
    if not os.path.exists(DESTINATION_ROOT):
        os.makedirs(DESTINATION_ROOT)
        print(f"📁 Created backup root: {DESTINATION_ROOT}")

    print(f"🚀 Mirroring structure from {SOURCE_ROOT}...")
    
    file_count = 0
    folder_count = 0

    # os.walk traverses every single sub-directory
    for root, dirs, files in os.walk(SOURCE_ROOT):
        # Filter only for CSV files in the current directory
        csv_files = [f for f in files if f.endswith('.csv')]
        
        if csv_files:
            # 1. Calculate the relative path from the source root
            # e.g., if root is /data/results/scene1/Ep1, rel_path is "scene1/Ep1"
            rel_path = os.path.relpath(root, SOURCE_ROOT)
            
            # 2. Create that exact same path in the Backup folder
            target_dir = os.path.join(DESTINATION_ROOT, rel_path)
            
            if not os.path.exists(target_dir):
                os.makedirs(target_dir)
                folder_count += 1
            
            # 3. Copy only the CSV files into the newly created folder
            for f in csv_files:
                source_file = os.path.join(root, f)
                destination_file = os.path.join(target_dir, f)
                
                shutil.copy2(source_file, destination_file)
                file_count += 1

    print("-" * 30)
    print(f"✅ Success!")
    print(f"📂 Folders Created: {folder_count}")
    print(f"📄 CSVs Copied:    {file_count}")
    print(f"📍 Location:       {DESTINATION_ROOT}")

if __name__ == "__main__":
    mirror_csv_structure()