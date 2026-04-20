import os
import shutil

base = r"c:\Users\Lenovo\Desktop\统计建模\images"

representative = [
    "patch_16_detailed.png",
    "patch_41_detailed.png", 
    "patch_3_detailed.png",
    "patch_16_detail.png",
    "patch_41_detail.png",
    "patch_3_detail.png",
    "patch_16_with_blocks.png",
    "patch_41_with_blocks.png",
    "patch_3_with_blocks.png"
]

cluster_files = [
    "cluster_1_blocks.png",
    "cluster_2_blocks.png", 
    "cluster_3_blocks.png"
]

other_files = [
    "detailed_patch_v2.png",
    "detailed_patch_1.png",
    "detailed_patch_2.png",
    "detailed_patch_3.png",
    "patch_7_detail.png",
    "patch_26_detail.png",
    "patch_33_detail.png",
    "grid_overview.png",
    "grid_visualization.png",
    "reachability_map.png",
    "truck_positions_map.png"
]

os.makedirs(os.path.join(base, "representative_patches"), exist_ok=True)
os.makedirs(os.path.join(base, "cluster_blocks"), exist_ok=True)
os.makedirs(os.path.join(base, "other"), exist_ok=True)

for f in representative:
    src = os.path.join(base, f)
    dst = os.path.join(base, "representative_patches", f)
    if os.path.exists(src):
        shutil.move(src, dst)
        print(f"Moved: {f} -> representative_patches/")

for f in cluster_files:
    src = os.path.join(base, f)
    dst = os.path.join(base, "cluster_blocks", f)
    if os.path.exists(src):
        shutil.move(src, dst)
        print(f"Moved: {f} -> cluster_blocks/")

for f in other_files:
    src = os.path.join(base, f)
    dst = os.path.join(base, "other", f)
    if os.path.exists(src):
        shutil.move(src, dst)
        print(f"Moved: {f} -> other/")

print("\nDone!")
