from pathlib import Path
import cv2
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def resize_frame(frame, frame_size):
    frame = cv2.resize(frame, (frame_size, frame_size))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame


def normalize_clip(clip):
    clip = clip.astype(np.float32) / 255.0
    return clip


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


def load_video_clip(video_path, start_frame=0, clip_len=16, frame_size=224):
    video_path = Path(video_path)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"Video has zero frames: {video_path}")

    start_frame = max(0, min(start_frame, total_frames - 1))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frames = []
    last_valid_frame = None

    for _ in range(clip_len):
        ret, frame = cap.read()

        if not ret:
            if last_valid_frame is not None:
                frame = last_valid_frame.copy()
            else:
                cap.release()
                raise RuntimeError(f"Could not read frame from: {video_path}")

        frame = resize_frame(frame, frame_size)
        last_valid_frame = frame.copy()
        frames.append(frame)

    cap.release()

    clip = np.stack(frames, axis=0)
    clip = normalize_clip(clip)

    return clip


def load_frame_folder_clip(folder_path, start_index=0, clip_len=16, frame_size=224):
    folder_path = Path(folder_path)

    frame_files = get_frame_files(folder_path)

    if len(frame_files) == 0:
        raise RuntimeError(f"No image frames found in folder: {folder_path}")

    start_index = max(0, min(start_index, len(frame_files) - 1))

    frames = []
    last_valid_frame = None

    for i in range(clip_len):
        index = start_index + i

        if index >= len(frame_files):
            index = len(frame_files) - 1

        frame_path = frame_files[index]
        frame = cv2.imread(str(frame_path))

        if frame is None:
            if last_valid_frame is not None:
                frame = last_valid_frame.copy()
            else:
                raise RuntimeError(f"Could not read image: {frame_path}")

        frame = resize_frame(frame, frame_size)
        last_valid_frame = frame.copy()
        frames.append(frame)

    clip = np.stack(frames, axis=0)
    clip = normalize_clip(clip)

    return clip


def load_clip(source_path, input_type, start=0, clip_len=16, frame_size=224):
    if input_type == "video":
        return load_video_clip(
            video_path=source_path,
            start_frame=start,
            clip_len=clip_len,
            frame_size=frame_size,
        )

    if input_type == "frame_folder":
        return load_frame_folder_clip(
            folder_path=source_path,
            start_index=start,
            clip_len=clip_len,
            frame_size=frame_size,
        )

    raise ValueError(f"Unsupported input_type: {input_type}")


def sample_start_index(num_frames, clip_len, mode="middle"):
    num_frames = int(num_frames)

    if num_frames <= clip_len:
        return 0

    if mode == "start":
        return 0

    if mode == "middle":
        return max(0, (num_frames - clip_len) // 2)

    if mode == "random":
        return int(np.random.randint(0, num_frames - clip_len + 1))

    return 0
