import os
from eval.eval import eval


dataset_path = "dataset/dancetrack/val"
out_path = "output/dancetrack"
exp_name = "val"

seqmap = os.path.join(out_path, exp_name, "val_seqmap.txt")

# Generate val_seqmap.txt from available sequences
seq_dirs = sorted([d for d in os.listdir(dataset_path) if d.startswith("dancetrack")])

with open(seqmap, "w") as f:
    f.write("name\n")
    for seq in seq_dirs:
        f.write(f"{seq}\n")

print(f"Evaluating {len(seq_dirs)} sequences...")
HOTA, IDF1, MOTA, AssA = eval(dataset_path, out_path, seqmap, exp_name, 1, False)
print(f"\nResults: HOTA={HOTA}, AssA={AssA}, IDF1={IDF1}, MOTA={MOTA}")
