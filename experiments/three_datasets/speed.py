"""Size, operation count, memory and speed of the paper's model (seed 42). Run on an idle GPU,
in runs/three/ after: source ./choice.env"""
import json, subprocess, time
import numpy as np, pandas as pd, torch
from pathlib import Path
from torch.utils.flop_counter import FlopCounterMode
from transformers import CLIPVisionModelWithProjection
from eval_common import clip_starts
from extract_features import MODEL_DIR, MEAN, STD, middle_frames
from train_features import FeatureHeteroVAD, snippet_scores

out = {}
out["gpu_busy_before"] = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                                        capture_output=True, text=True).stdout.strip()
out["gpu"] = torch.cuda.get_device_name(0)
clip = CLIPVisionModelWithProjection.from_pretrained(MODEL_DIR).cuda().eval()
head = FeatureHeteroVAD().cuda().eval()
head.load_state_dict(torch.load(Path("checkpoints/clip_hetero3_seed42_best.pth"))["model_state_dict"])
out["encoder_params"] = sum(p.numel() for p in clip.parameters())
out["head_params"] = sum(p.numel() for p in head.parameters())

with torch.no_grad(), FlopCounterMode(display=False) as fc:
    clip(pixel_values=torch.zeros(1, 3, 224, 224, device="cuda"))
out["encoder_gmac_per_image"] = fc.get_total_flops() / 2 / 1e9
# temporal head, multiply-accumulate operations for one snippet at test time
gru = 2 * 3 * (256 * 256 + 256 * 256)
linear = 768 * 256 + 512 * 256 + 256 * 256 + 256
out["head_gmac_per_snippet"] = (gru + linear) / 1e9

def timed(fn, repeat, warm=10):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(repeat):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / repeat

@torch.no_grad()
def encode(x):
    with torch.autocast("cuda", dtype=torch.float16):
        return clip(pixel_values=x).image_embeds

one, many = torch.randn(1, 3, 224, 224, device="cuda"), torch.randn(128, 3, 224, 224, device="cuda")
out["encoder_ms_one_image"] = 1000 * timed(lambda: encode(one), 200)
torch.cuda.reset_peak_memory_stats()
encode(one)
out["peak_gpu_mb_one_image"] = torch.cuda.max_memory_allocated() / 2**20
out["encoder_images_per_s_batch128"] = 128 / timed(lambda: encode(many), 20, 3)
window = np.random.randn(256, 768).astype(np.float32)
out["head_ms_per_256_snippets"] = 1000 * timed(lambda: snippet_scores(head, window, "cuda"), 200)

# whole pipeline from the video file: decode, resize, encode, score (one process)
df = pd.read_csv("data/metadata/metadata_all.csv")
test = df[(df.split == "test") & (df.input_type != "frame_folder")]
sample = pd.concat([test[test.dataset_name == d].sample(10, random_state=0) for d in ["ucfcrime", "xdviolence"]])
mean = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1); std = torch.tensor(STD, device="cuda").view(1, 3, 1, 1)
torch.cuda.reset_peak_memory_stats()
frames_total, snippets_total, decode_s, total_s = 0, 0, 0.0, 0.0
for row in sample.to_dict("records"):
    n = int(row["num_frames"])
    positions = [min(n - 1, s + 8) for s in clip_starts(n, 16)]
    t0 = time.perf_counter()
    images = np.stack(list(middle_frames(row, positions)))
    t1 = time.perf_counter()
    feats = []
    for i in range(0, len(images), 128):
        x = torch.from_numpy(images[i:i + 128]).cuda().permute(0, 3, 1, 2).float().div_(255).sub_(mean).div_(std)
        feats.append(encode(x).float())
    snippet_scores(head, torch.cat(feats).cpu().numpy(), "cuda")
    torch.cuda.synchronize(); t2 = time.perf_counter()
    frames_total += n; snippets_total += len(positions); decode_s += t1 - t0; total_s += t2 - t0
out["pipeline_videos"] = len(sample)
out["pipeline_video_frames"] = int(frames_total)
out["pipeline_snippets"] = int(snippets_total)
out["pipeline_seconds"] = total_s
out["pipeline_decode_share"] = decode_s / total_s
out["pipeline_video_frames_per_s"] = frames_total / total_s
out["pipeline_peak_gpu_mb_batch128"] = torch.cuda.max_memory_allocated() / 2**20
Path("results/speed_l14.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
