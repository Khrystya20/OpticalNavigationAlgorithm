import os
import csv
import cv2
import numpy as np
import torch
import rasterio
from superpoint import SuperPoint

# === Parameters ===
tile_dir = 'fragments' # Directory containing image tiles-old
tiff_path = 'map.tif' # Path to the GeoTIFF file
output_npz_path = 'fragments_features_superpoint.npz' # Output file to store features
max_keypoints = 1024 # Max keypoints

# === Load SuperPoint model ===
device = 'cuda' if torch.cuda.is_available() else 'cpu'
superpoint = SuperPoint({'max_keypoints': max_keypoints}).to(device).eval()
print("SuperPoint model loaded")

# === Read GeoTIFF transform and dimensions ===
with rasterio.open(tiff_path) as src:
    transform = src.transform  # Affine transform for pixel to geographic coords
    width, height = src.width, src.height
    print(f"GeoTIFF transform obtained: {transform}")

# === Prepare lists to store features and metadata ===
all_keypoints = []      # Keypoints from each tile
all_descriptors = []    # Descriptors for each keypoint
all_gps_coords = []     # GPS coordinates of each keypoint
all_filenames = []      # Tile filenames
all_tile_xy = []        # Tile (x, y) indices
all_pixel_xy = []       # Pixel (x, y) position on full map
all_centers_gps = []    # Center GPS coordinates of the tile

# === Process each tile ===
with open(os.path.join(tile_dir, "tile_coordinates.csv")) as f:
    reader = csv.DictReader(f)
    for row in reader:
        # Skip tiles-old marked as padding
        if row["is_padding_tile"] == "1":
            continue
        # Read tile metadata
        filename = row["filename"]
        tile_path = os.path.join(tile_dir, filename)
        tile_x, tile_y = int(row["tile_x"]), int(row["tile_y"])
        pixel_x, pixel_y = int(row["pixel_x"]), int(row["pixel_y"])
        lat_center, lon_center = float(row["lat_center"]), float(row["lon_center"])

        # Load grayscale image
        img = cv2.imread(tile_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Failed to load {filename}")
            continue

        # Prepare image tensor for SuperPoint model
        img_tensor = torch.from_numpy(img.astype(np.float32) / 255.)[None, None].to(device)

        with torch.no_grad():
            # Get predictions: keypoints (N, 2) and descriptors (N, 256)
            pred = superpoint({'image': img_tensor})
            keypoints = pred['keypoints'][0].cpu().numpy()
            descriptors = pred['descriptors'][0].cpu().numpy().T # Transpose to (N, 256)

        if descriptors.shape[0] == 0:
            print(f"[!] {filename} — no features. Skipped.")
            continue

        # Compute GPS coordinates for each keypoint
        gps_coords = []
        for kp in keypoints:
            px = pixel_x + kp[0] # Global pixel x within the full map
            py = pixel_y + kp[1] # Global pixel y within the full map
            # Transforming the coordinates of each keypoint (within the tile) into global GPS coordinates
            lon, lat = rasterio.transform.xy(transform, py, px, offset='center')
            gps_coords.append([lat, lon])

        # Append results to storage lists
        all_keypoints.append(keypoints)
        all_descriptors.append(descriptors)
        all_gps_coords.append(np.array(gps_coords))
        all_filenames.append(filename)
        all_tile_xy.append([tile_x, tile_y])
        all_pixel_xy.append([pixel_x, pixel_y])
        all_centers_gps.append([lat_center, lon_center])

        print(f"{filename}: {len(keypoints)} keypoints")

# === Save all extracted data to a compressed .npz file ===
np.savez_compressed(output_npz_path,
                    filenames=np.array(all_filenames),
                    tile_xy=np.array(all_tile_xy),
                    pixel_xy=np.array(all_pixel_xy),
                    center_gps=np.array(all_centers_gps),
                    keypoints=np.array(all_keypoints, dtype=object), # Per-tile keypoints
                    descriptors=np.array(all_descriptors, dtype=object), # Per-tile descriptors
                    gps=np.array(all_gps_coords, dtype=object) # Per-keypoint GPS coords
)

print(f"Successfully saved {len(all_filenames)} tiles to '{output_npz_path}'")