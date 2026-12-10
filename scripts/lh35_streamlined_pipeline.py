"""Streamlined single-entry pipeline: Cut -> Prefilter -> Extract -> Optional Cleanup."""
import argparse
import os
import shutil
import subprocess
import sys

PYTHON = r"D:\Leibniz_Math_Research\.venv312\Scripts\python.exe"
SCRIPTS = r"D:\Leibniz_Math_Research\scripts"


def run_step(cmd, desc):
    print(f"=== {desc} ===", flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description="Streamlined LH35 Cut + Extract Pipeline")
    ap.add_argument("--vols", nargs="+", required=True, help="Volume IDs to process")
    ap.add_argument("--cut-first", action="store_true", help="Run zero-miss cutter before scanning")
    ap.add_argument("--cleanup-crops", action="store_true", help="Remove raw crop images after extraction")
    ap.add_argument("--skip-done", action="store_true", default=True)
    args = ap.parse_args()

    if args.cut_first:
        run_step(
            [PYTHON, "-u", os.path.join(SCRIPTS, "download_and_cut_remaining_lh35.py"), "--vols", *args.vols],
            f"Step 1: Cut formulas for {len(args.vols)} volume(s)",
        )

    scan_cmd = [PYTHON, "-u", os.path.join(SCRIPTS, "scan_lh35_volume_production.py"), "--vols", *args.vols]
    if args.skip_done:
        scan_cmd.append("--skip-done")
    run_step(scan_cmd, f"Step 2: Prefilter + Extract for {len(args.vols)} volume(s)")

    if args.cleanup_crops:
        for v in args.vols:
            crop_dir = os.path.join(r"E:\Leibniz_LH35_Crops", v)
            if os.path.exists(crop_dir):
                shutil.rmtree(crop_dir, ignore_errors=True)
                print(f"Cleaned temporary crops: {crop_dir}", flush=True)


if __name__ == "__main__":
    main()
