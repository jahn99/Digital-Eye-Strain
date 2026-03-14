"""
Digital Eye Strain Camera — Production-Grade OpenCV Viewer
=========================================================
Controls:
  ESC / Q  — Quit
  S        — Save screenshot (PNG)
  R        — Toggle video recording (MP4)
  F        — Toggle fullscreen
  G        — Toggle grayscale
  P        — Pause / Resume
  +/-      — Increase / Decrease brightness
  H        — Show / Hide HUD
"""

import cv2
import numpy as np
import time
import sys
import os
from datetime import datetime


# ─── Configuration ────────────────────────────────────────────────────────────

CAMERA_INDEX      = 0          # Change to 1, 2, … for external webcam
WINDOW_TITLE      = "Digital Eye Strain Camera"
TARGET_FPS        = 30
FRAME_WIDTH       = 1280       # Set to None to use camera default
FRAME_HEIGHT      = 720        # Set to None to use camera default
FONT              = cv2.FONT_HERSHEY_SIMPLEX
OUTPUT_DIR        = "captures"  # Directory for screenshots & recordings

# ─── Utilities ────────────────────────────────────────────────────────────────

def ensure_output_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def draw_hud(frame: np.ndarray, state: dict) -> np.ndarray:
    """Overlay status information on the frame."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Semi-transparent top bar
    cv2.rectangle(overlay, (0, 0), (w, 40), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    # FPS
    fps_text = f"FPS: {state['fps']:.1f}"
    cv2.putText(frame, fps_text, (10, 28), FONT, 0.7, (0, 255, 120), 2, cv2.LINE_AA)

    # Resolution
    res_text = f"{w}x{h}"
    cv2.putText(frame, res_text, (w // 2 - 50, 28), FONT, 0.7, (200, 200, 200), 1, cv2.LINE_AA)

    # Timestamp
    ts = datetime.now().strftime("%H:%M:%S")
    cv2.putText(frame, ts, (w - 100, 28), FONT, 0.7, (200, 200, 200), 1, cv2.LINE_AA)

    # Recording indicator
    if state["recording"]:
        cv2.circle(frame, (w - 130, 22), 8, (0, 0, 255), -1)
        cv2.putText(frame, "REC", (w - 118, 28), FONT, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

    # Paused indicator
    if state["paused"]:
        cv2.putText(frame, "PAUSED", w // 2 - 60, h // 2,
                    FONT, 1.5, (0, 200, 255), 3, cv2.LINE_AA)

    # Bottom bar — controls hint
    cv2.rectangle(frame, (0, h - 30), (w, h), (0, 0, 0), -1)
    hint = "ESC/Q: Quit | S: Screenshot | R: Record | F: Fullscreen | G: Grayscale | P: Pause | H: HUD"
    cv2.putText(frame, hint, (6, h - 8), FONT, 0.42, (160, 160, 160), 1, cv2.LINE_AA)

    # Brightness indicator
    bright_text = f"Brightness: {state['brightness']:+d}"
    cv2.putText(frame, bright_text, (10, h - 40), FONT, 0.55, (180, 180, 255), 1, cv2.LINE_AA)

    return frame


def apply_brightness(frame: np.ndarray, value: int) -> np.ndarray:
    """Adjust brightness by adding a scalar value (can be negative)."""
    if value == 0:
        return frame
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.int32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] + value, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def open_camera(index: int, width, height) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera at index {index}.")
    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
    return cap


def create_writer(cap: cv2.VideoCapture, path: str) -> cv2.VideoWriter:
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(path, fourcc, fps, (w, h))


# ─── Main Loop ────────────────────────────────────────────────────────────────

def main() -> None:
    ensure_output_dir(OUTPUT_DIR)

    # Open camera
    try:
        cap = open_camera(CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT)
    except RuntimeError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)

    # Application state
    state = {
        "fps":        0.0,
        "recording":  False,
        "paused":     False,
        "grayscale":  False,
        "fullscreen": False,
        "show_hud":   True,
        "brightness": 0,
    }

    writer: cv2.VideoWriter | None = None
    prev_time = time.perf_counter()
    frame_count = 0
    last_frame: np.ndarray | None = None  # For pause hold

    print(f"[INFO] Camera opened. Press H to toggle HUD. ESC/Q to quit.")

    while True:
        if not state["paused"]:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Frame capture failed — retrying…")
                time.sleep(0.05)
                continue
            last_frame = frame.copy()
        else:
            frame = last_frame.copy() if last_frame is not None else np.zeros(
                (FRAME_HEIGHT or 480, FRAME_WIDTH or 640, 3), dtype=np.uint8)

        # ── Processing ──
        if state["grayscale"]:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        frame = apply_brightness(frame, state["brightness"])

        # ── FPS calculation ──
        frame_count += 1
        now = time.perf_counter()
        elapsed = now - prev_time
        if elapsed >= 0.5:
            state["fps"] = frame_count / elapsed
            frame_count = 0
            prev_time = now

        # ── Recording ──
        if state["recording"] and writer:
            writer.write(frame)

        # ── HUD overlay ──
        display = draw_hud(frame.copy(), state) if state["show_hud"] else frame.copy()

        cv2.imshow(WINDOW_TITLE, display)

        # ── Key handling ──
        key = cv2.waitKey(1) & 0xFF

        if key in (27, ord("q"), ord("Q")):          # ESC or Q → quit
            break

        elif key in (ord("s"), ord("S")):             # Screenshot
            path = os.path.join(OUTPUT_DIR, f"screenshot_{timestamp()}.png")
            cv2.imwrite(path, frame)
            print(f"[INFO] Screenshot saved: {path}")

        elif key in (ord("r"), ord("R")):             # Toggle recording
            if not state["recording"]:
                path = os.path.join(OUTPUT_DIR, f"recording_{timestamp()}.mp4")
                writer = create_writer(cap, path)
                state["recording"] = True
                print(f"[INFO] Recording started: {path}")
            else:
                state["recording"] = False
                if writer:
                    writer.release()
                    writer = None
                print("[INFO] Recording stopped.")

        elif key in (ord("f"), ord("F")):             # Toggle fullscreen
            state["fullscreen"] = not state["fullscreen"]
            flag = cv2.WINDOW_FULLSCREEN if state["fullscreen"] else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN, flag)

        elif key in (ord("g"), ord("G")):             # Toggle grayscale
            state["grayscale"] = not state["grayscale"]

        elif key in (ord("p"), ord("P")):             # Toggle pause
            state["paused"] = not state["paused"]

        elif key in (ord("+"), ord("=")):             # Brightness up
            state["brightness"] = min(state["brightness"] + 10, 100)

        elif key in (ord("-"), ord("_")):             # Brightness down
            state["brightness"] = max(state["brightness"] - 10, -100)

        elif key in (ord("h"), ord("H")):             # Toggle HUD
            state["show_hud"] = not state["show_hud"]

    # ── Cleanup ──
    if state["recording"] and writer:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Camera released. Goodbye.")


if __name__ == "__main__":
    main()