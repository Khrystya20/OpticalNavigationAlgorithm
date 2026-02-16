import os
import csv
import numpy as np
from PIL import Image
import rasterio
from rasterio.windows import Window
from rasterio.warp import transform as transform_coords
from geopy.distance import geodesic

# Convert projection coordinates to WGS84 (lat, lon)
def proj_to_gps(x, y):
    lon, lat = transform_coords(crs, "EPSG:4326", [x], [y])
    return lat[0], lon[0]

# === Input Parameters ===
tiff_path = "map.tif"
output_dir = "fragments"
drone_fov_m = 99  # Field of view in meters
scaling_factor = 3  # Scaling factor for reducing tile size

# === Open GeoTIFF and extract metadata ===
with rasterio.open(tiff_path) as src:
    # width and height of the image in pixels
    width, height = src.width, src.height
    # affine transformation matrix to convert pixel coordinates to spatial coordinates (e.g., meters or degrees)
    transform = src.transform
    # Coordinate Reference System (CRS)
    crs = src.crs

    print(f"Map size in pixels: {width} px (W) × {height} px (H)")

    # Corner coordinates in the map's projection system (e.g., meters or degrees)
    top_left_proj = rasterio.transform.xy(transform, 0, 0, offset='ul')
    top_right_proj = rasterio.transform.xy(transform, 0, width, offset='ur')
    bottom_left_proj = rasterio.transform.xy(transform, height, 0, offset='ll')
    bottom_right_proj = rasterio.transform.xy(transform, height, width, offset='lr')

    # Convert projected coordinates to GPS (latitude, longitude)
    gps_top_left = proj_to_gps(*top_left_proj)
    gps_top_right = proj_to_gps(*top_right_proj)
    gps_bottom_left = proj_to_gps(*bottom_left_proj)
    gps_bottom_right = proj_to_gps(*bottom_right_proj)

    # Compute map size in meters
    map_width_m = geodesic(gps_top_left, gps_top_right).meters
    map_height_m = geodesic(gps_top_left, gps_bottom_left).meters
    print(f"Map size: {map_width_m:.2f} m (W) × {map_height_m:.2f} m (H)")

    # Compute pixels per meter
    pixels_per_meter_x = width / map_width_m
    pixels_per_meter_y = height / map_height_m

    # Determine tile size in pixels
    tile_size_x = int(drone_fov_m * pixels_per_meter_x / scaling_factor)
    tile_size_y = int(drone_fov_m * pixels_per_meter_y / scaling_factor)
    tile_size = min(tile_size_x, tile_size_y)
    print(f"Tile size: {tile_size} pixels")

# === Prepare output ===
os.makedirs(output_dir, exist_ok=True)
csv_path = os.path.join(output_dir, "tile_coordinates.csv")
csv_header = [
    "filename", "lat_A", "lon_A", "lat_C", "lon_C",
    "lat_center", "lon_center", "tile_x", "tile_y",
    "pixel_x", "pixel_y", "is_padding_tile"
]

# === Process and tile the image ===
with rasterio.open(tiff_path) as src, open(csv_path, "w", newline="") as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(csv_header)

    # Add padding if needed to make dimensions divisible by tile_size
    pad_x = (tile_size - width % tile_size) % tile_size
    pad_y = (tile_size - height % tile_size) % tile_size
    new_width, new_height = width + pad_x, height + pad_y

    # Read full image with padding (black background)
    full_image = np.zeros((src.count, new_height, new_width), dtype=src.dtypes[0])
    full_image[:, :height, :width] = src.read()

    # Calculate the quantity of tiles-old
    n_tiles_x = new_width // tile_size
    n_tiles_y = new_height // tile_size
    np.save(os.path.join(output_dir, "tile_grid_shape.npy"), np.array([n_tiles_x, n_tiles_y]))
    print(f"Total tiles-old: {n_tiles_x} × {n_tiles_y}")
    print(f"Original size: {width}×{height}, Padded size: {new_width}×{new_height}")

    # Iterate through tiles-old
    for ty in range(n_tiles_y):
        for tx in range(n_tiles_x):
            i = tx * tile_size
            j = ty * tile_size
            window = Window(i, j, tile_size, tile_size)
            tile = full_image[:, j:j + tile_size, i:i + tile_size]
            img = np.moveaxis(tile, 0, -1)  # C×H×W → H×W×C
            img_pil = Image.fromarray(img).convert("RGB")
            filename = f"width_{tx}_height_{ty}.jpg"
            img_pil.save(os.path.join(output_dir, filename))

            # Get coordinates of top-left, bottom-right, and center of the tile
            lon_A, lat_A = rasterio.transform.xy(transform, j, i, offset='ul')
            lon_C, lat_C = rasterio.transform.xy(transform, j + tile_size, i + tile_size, offset='lr')
            center_x, center_y = i + tile_size // 2, j + tile_size // 2
            lon_center, lat_center = rasterio.transform.xy(transform, center_y, center_x, offset='center')

            # Check if tile exceeds original image bounds
            is_padding = int(i + tile_size > width or j + tile_size > height)

            # Write tile metadata to CSV
            writer.writerow([
                filename,
                lat_A, lon_A,
                lat_C, lon_C,
                lat_center, lon_center,
                tx, ty,
                i, j,
                is_padding
            ])

            print(f"Saved {filename}")

print("Done.")