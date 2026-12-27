"""Frame reading helpers."""
from pathlib import Path

import cv2


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def resize_frame(frame, frame_size):
    frame = cv2.resize(frame, (frame_size, frame_size))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame


def get_frame_files(folder_path):
    folder_path = Path(folder_path)

    files = []
    for p in folder_path.iterdir():
        if not p.is_file():
            continue

        name = p.name.lower()

        if name.startswith(".") or name.startswith("._"):
            continue

        if p.suffix.lower() in IMAGE_EXTS:
            files.append(p)

    return sorted(files, key=lambda x: x.name)
