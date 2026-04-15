"""Apply val-half-friendly postprocess to raw tracker outputs and re-evaluate."""
import sys, os, glob, shutil
sys.path.insert(0, ".")
import numpy as np
from postprocess.pipeline import valhalf_pipeline, write_results_score

def process_dir(in_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    pipe = valhalf_pipeline()
    for src in sorted(glob.glob(os.path.join(in_dir, "*.txt"))):
        name = os.path.basename(src)
        if name in ("val_seqmap.txt", "pedestrian_summary.txt"):
            continue
        try:
            data = np.loadtxt(src, dtype=np.float64, delimiter=",")
            if data.ndim == 1 or data.shape[0] == 0:
                shutil.copy(src, os.path.join(out_dir, name))
                continue
            out = pipe.run(data)
            out = out[1:]
            out = out[out[:, 0].argsort()]
            write_results_score(os.path.join(out_dir, name), out)
        except Exception as e:
            print(f"  skip {name}: {e}")

if __name__ == "__main__":
    in_dir = sys.argv[1]
    out_dir = sys.argv[2]
    process_dir(in_dir, out_dir)
    print(f"Wrote val-half PP outputs to {out_dir}")
