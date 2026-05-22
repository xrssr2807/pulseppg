"""Convert pkl files to npy organized by user folders with train/val split."""
import pickle, pathlib, numpy as np, shutil, gc, resource, os
from collections import defaultdict
from tqdm import tqdm

def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024

SRC = pathlib.Path("/root/autodl-tmp/our data")
OUT = pathlib.Path("/root/autodl-tmp/pulseppg/pulseppg/data/datasets/our_data")

# Scan all pkl files
files = sorted(SRC.glob("combined_processed_data_2d_part*.pkl"))
print(f"Found {len(files)} pkl files, RSS={rss()}MB")

# Group by part number
part_files = defaultdict(list)
for f in files:
    # e.g. part001, part100, part5772
    name = f.name  # combined_processed_data_2d_part001_0.pkl
    after_part = name.split("part")[1]  # "001_0.pkl"
    part = after_part.split("_")[0]  # "001"
    seg = int(after_part.split("_")[1].replace(".pkl", ""))
    part_files[part].append((seg, f))

print(f"Found {len(part_files)} unique parts, RSS={rss()}MB")

# Sort segments within each part
for part in part_files:
    part_files[part].sort(key=lambda x: x[0])

# Split parts: 90% train, 10% val
parts = sorted(part_files.keys())
np.random.seed(42)
np.random.shuffle(parts)
split = int(0.9 * len(parts))
train_parts = set(parts[:split])
val_parts = set(parts[split:])
print(f"Train: {len(train_parts)} parts | Val: {len(val_parts)} parts, RSS={rss()}MB")

# Clean and create output dirs
for split_dir in [OUT / "train", OUT / "val"]:
    if split_dir.exists():
        shutil.rmtree(split_dir)
    split_dir.mkdir(parents=True)

# Convert each part
for split_name, parts_set in [("train", train_parts), ("val", val_parts)]:
    split_dir = OUT / split_name
    for part in tqdm(sorted(parts_set), desc=f"Converting {split_name}"):
        user_dir = split_dir / f"part{part}"
        user_dir.mkdir(exist_ok=True)
        for seg, f in part_files[part]:
            try:
                with open(f, 'rb') as fp:
                    d = pickle.load(fp)
                data = d['data']
                if data.shape == (1, 3000):
                    data = data.T
                np.save(str(user_dir / f"{seg}.npy"), data.astype(np.float32))
            except:
                pass  # skip corrupted files
    gc.collect()
    print(f"{split_name} done, RSS={rss()}MB")

print(f"All done! Train: {len(train_parts)} users, Val: {len(val_parts)} users")
