import os
import csv

def export_folder_names():
    # Define the source path and output path
    source_path = "/workspace/data/dualmap/output/maps"
    output_csv = "/workspace/map_folders.csv"

    # Check if the source directory exists
    if not os.path.exists(source_path):
        print(f"❌ Error: The path {source_path} does not exist.")
        return

    try:
        # Get all entries in the directory
        entries = os.listdir(source_path)

        # Filter to keep only folders (exclude files)
        folder_names = [entry for entry in entries if os.path.isdir(os.path.join(source_path, entry))]

        # Sort the names alphabetically
        folder_names.sort()

        # Write the names to the CSV file
        with open(output_csv, mode='w', newline='', encoding='utf-8') as csv_file:
            writer = csv.writer(csv_file)
            # Write a header row
            writer.writerow(["folder_name", "voxel_size", "rerun? (y/n)"])
            
            # Write each folder name as a new row
            for name in folder_names:
                writer.writerow([name])

        print(f"✅ Success! Saved {len(folder_names)} folder names to {output_csv}")

    except PermissionError:
        print("❌ Error: Permission denied. Try running with elevated privileges.")
    except Exception as e:
        print(f"❌ An unexpected error occurred: {e}")

if __name__ == "__main__":
    export_folder_names()