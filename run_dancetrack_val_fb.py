"""Run DanceTrack val with forward-backward fusion."""
from util.run_ucmc import make_args
from tracker.backward_fusion import run_forward_backward_fusion

if __name__ == '__main__':
    det_path = "det_results/dancetrack_yolox_x"
    cam_path = "cam_para/DanceTrack"
    gmc_path = "gmc/dancetrack"
    out_path = "output/dancetrack"
    exp_name = "val"
    dataset = "DanceTrack"
    args = make_args()
    run_forward_backward_fusion(args, det_path, cam_path, gmc_path, out_path, exp_name, dataset)
