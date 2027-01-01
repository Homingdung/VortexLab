"""CLI renderer for VortexLab: python -m vortexlab.render --case 02 --style scientific."""

from __future__ import annotations

import argparse
from pathlib import Path

from .rendering import render_series_to_video

MAIN_VIDEO_NAMES = {
    "02": "02_leapfrogging_vortex_rings",
    "04": "04_trefoil_vortex_knot",
    "05": "05_hopf_linked_vortex_rings",
    "06a": "06a_double_harris_reconnection",
    "06b": "06_magnetic_reconnection",
}


def main():
    parser = argparse.ArgumentParser(description="Render saved VortexLab .vti snapshots to MP4 + 4K still.")
    parser.add_argument("--case", required=True, choices=list(MAIN_VIDEO_NAMES.keys()))
    parser.add_argument("--preset", default="preview", choices=["preview", "production"])
    parser.add_argument("--style", default="scientific", choices=["scientific", "cinematic"])
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    args = parser.parse_args()

    root = Path(".")
    vti_dir = root / "outputs" / f"case_{args.case}_{args.preset}" / "vti"
    base_name = MAIN_VIDEO_NAMES[args.case]
    videos_dir = root / "outputs" / "videos"
    out_mp4 = videos_dir / f"{base_name}_{args.style}_{args.preset}.mp4"
    thumb_4k = videos_dir / f"{base_name}_{args.style}_{args.preset}_4k.png"

    res = render_series_to_video(
        vti_dir=vti_dir,
        out_mp4=out_mp4,
        case_id=args.case,
        style=args.style,
        fps=args.fps,
        window_size=(args.width, args.height),
        thumb_4k_path=thumb_4k,
    )
    print(f"[VortexLab] Rendered {res['n_frames']} frames -> {res['mp4']} (+ 4K still: {thumb_4k})")


if __name__ == "__main__":
    main()
