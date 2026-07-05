"""Snap chessboard frames from a live GoPro FrameSource for calibration. Shows the feed;
press SPACE to save a frame, q to quit. Saves to calib_images/frame_NNN.png.

Usage:
  python calibrate/capture_chessboard.py --source 0            # V4L2 capture card
  python calibrate/capture_chessboard.py --source rtsp://...   # GoPro Webcam-mode stream
"""

from __future__ import annotations

import argparse
import os
import time

import cv2

from uav_target_locator.capture import FrameSource


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="int device, /dev/videoN, or stream URL")
    ap.add_argument("--out", default="calib_images")
    args = ap.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source

    os.makedirs(args.out, exist_ok=True)
    fs = FrameSource(source).start()
    print("SPACE=save frame, q=quit")
    n = 0
    try:
        while True:
            frame = fs.read()
            if frame is None:
                time.sleep(0.05)
                continue
            cv2.imshow("chessboard capture (SPACE=save, q=quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                path = os.path.join(args.out, f"frame_{n:03d}.png")
                cv2.imwrite(path, frame)
                print("saved", path)
                n += 1
            elif key == ord("q"):
                break
    finally:
        fs.stop()
        cv2.destroyAllWindows()
        print(f"captured {n} frames into {args.out}/")


if __name__ == "__main__":
    main()
