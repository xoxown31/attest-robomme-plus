"""Host-side vision tool service (runs OUTSIDE the agent sandbox, in the sam3 env).

python vision_server.py <socket>[,<socket>...] [--log file] [--tools sam3,gdino,cotracker]
Wire format (client -> server): recv_bytes JSON header, then recv_bytes raw uint8 body. Never unpickled.
  {"op": "segment", "h", "w", "text"|None, "box"|None, "threshold"}            body = H*W*3 RGB
  {"op": "detect",  "h", "w", "text", "box_threshold", "text_threshold"}        body = H*W*3 RGB
  {"op": "track",   "t", "h", "w", "queries": [[frame, x, y], ...], "mode": "offline"} body = T*H*W*3 RGB
Server -> client: ("ok", result) | ("err", message)   (python tuples of plain types; the server is trusted)
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from multiprocessing.connection import Listener

import numpy as np

SAM3_CKPT = "<MODELS>/hub/models--facebook--sam3/snapshots"
GDINO = "<MODELS>/hub/models--IDEA-Research--grounding-dino-base/snapshots"
DINO = "<MODELS>/hub/models--facebook--dinov2-base/snapshots"
COTRACKER = "<ROOT>/memlayer/models/scaled_offline.pth"
MAX_HEAD, MAX_BODY = 1 << 20, 1 << 28


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sock"); ap.add_argument("--log", default=None)
    ap.add_argument("--tools", default="sam3,gdino,cotracker,dino")
    a = ap.parse_args()
    tools = set(a.tools.split(","))
    import torch
    from PIL import Image
    lock = threading.Lock()
    M = {}
    if "sam3" in tools:
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        ck = os.path.join(SAM3_CKPT, os.listdir(SAM3_CKPT)[0], "sam3.pt")
        M["sam3"] = build_sam3_image_model(checkpoint_path=ck, device="cuda", load_from_HF=False)
    if "gdino" in tools:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        p = os.path.join(GDINO, os.listdir(GDINO)[0])
        M["gdino_proc"] = AutoProcessor.from_pretrained(p)
        M["gdino"] = AutoModelForZeroShotObjectDetection.from_pretrained(p).to("cuda").eval()
    if "cotracker" in tools:
        from cotracker.predictor import CoTrackerPredictor
        M["cotracker"] = CoTrackerPredictor(checkpoint=COTRACKER, offline=True, window_len=60).to("cuda").eval()

    if "dino" in tools:
        from transformers import AutoModel, AutoImageProcessor
        p = os.path.join(DINO, os.listdir(DINO)[0])
        M["dino_proc"] = AutoImageProcessor.from_pretrained(p)
        M["dino"] = AutoModel.from_pretrained(p).to("cuda").eval()

    def embed(imgs):
        with lock, torch.inference_mode():
            inp = M["dino_proc"](images=[Image.fromarray(x) for x in imgs], return_tensors="pt").to("cuda")
            hs = M["dino"](**inp).last_hidden_state
            f = torch.cat([hs[:, 0], hs[:, 1:].mean(1)], 1).float().cpu().numpy()
        return f.astype(np.float32).tolist()

    def segment(rgb, text, box, thr):
        img = Image.fromarray(rgb)
        with lock, torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            proc = Sam3Processor(M["sam3"], device="cuda", confidence_threshold=float(thr))
            st = proc.set_image(img); proc.reset_all_prompts(st)
            if text:
                st = proc.set_text_prompt(state=st, prompt=str(text))
            if box is not None:
                x0, y0, x1, y1 = box; W, H = img.size
                st = proc.add_geometric_prompt(state=st, box=[(x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H], label=True)
            sc = st["scores"].float().cpu().numpy(); bx = st["boxes"].float().cpu().numpy(); mk = st["masks"].cpu().numpy()
        hw = mk.shape[-2:] if len(sc) else rgb.shape[:2]
        out = [{"mask_bits": np.packbits(mk[i].reshape(hw).astype(bool)).tobytes(), "hw": [int(hw[0]), int(hw[1])],
                "score": float(sc[i]), "box_xyxy": [float(v) for v in bx[i]]} for i in range(len(sc))]
        return sorted(out, key=lambda r: -r["score"])

    def detect(rgb, text, bthr, tthr):
        img = Image.fromarray(rgb)
        with lock, torch.inference_mode():
            inp = M["gdino_proc"](images=img, text=text, return_tensors="pt").to("cuda")
            o = M["gdino"](**inp)
            r = M["gdino_proc"].post_process_grounded_object_detection(o, inp.input_ids, threshold=bthr, text_threshold=tthr,
                                                                       target_sizes=[img.size[::-1]])[0]
        labels = r.get("text_labels", r.get("labels"))
        out = [{"box_xyxy": [float(v) for v in r["boxes"][i].tolist()], "score": float(r["scores"][i]), "label": str(labels[i])}
               for i in range(len(r["scores"]))]
        return sorted(out, key=lambda d: -d["score"])

    def track(video, queries):
        v = torch.from_numpy(video).permute(0, 3, 1, 2)[None].float().cuda()
        q = torch.tensor(queries, dtype=torch.float32)[None].cuda()
        with lock, torch.inference_mode():
            tr, vis = M["cotracker"](v, queries=q)
        return {"tracks": tr[0].cpu().numpy().astype(np.float32).tolist(), "visible": vis[0].cpu().numpy().astype(bool).tolist()}

    def handle(h, body):
        op = h.get("op")
        if op in ("segment", "detect"):
            H, W = int(h["h"]), int(h["w"])
            if not (0 < H <= 2000 and 0 < W <= 2000) or len(body) != H * W * 3:
                raise ValueError("bad image")
            rgb = np.frombuffer(body, np.uint8).reshape(H, W, 3).copy()
            if op == "segment":
                if "sam3" not in M: raise ValueError("segment not available")
                text = None if h.get("text") is None else str(h["text"])[:200]
                box = None if h.get("box") is None else [float(x) for x in h["box"]][:4]
                if text is None and box is None: raise ValueError("give text and/or box")
                return segment(rgb, text, box, float(h.get("threshold", 0.3)))
            if "gdino" not in M: raise ValueError("detect not available")
            text = str(h["text"])[:300]
            return detect(rgb, text, float(h.get("box_threshold", 0.35)), float(h.get("text_threshold", 0.25)))
        if op == "embed":
            if "dino" not in M: raise ValueError("embed not available")
            N, H, W = int(h["n"]), int(h["h"]), int(h["w"])
            if not (0 < N <= 64 and 0 < H <= 1000 and 0 < W <= 1000) or len(body) != N * H * W * 3:
                raise ValueError("bad images")
            return embed(np.frombuffer(body, np.uint8).reshape(N, H, W, 3))
        if op == "track":
            if "cotracker" not in M: raise ValueError("track not available")
            T, H, W = int(h["t"]), int(h["h"]), int(h["w"])
            if not (0 < T <= 1500 and 0 < H <= 1000 and 0 < W <= 1000) or len(body) != T * H * W * 3:
                raise ValueError("bad video")
            qs = [[float(x) for x in q][:3] for q in h["queries"]][:256]
            if not qs: raise ValueError("no queries")
            return track(np.frombuffer(body, np.uint8).reshape(T, H, W, 3), qs)
        raise ValueError(f"unknown op {op!r}")

    def serve(conn):
        try:
            while True:
                try:
                    head = conn.recv_bytes(MAX_HEAD); body = conn.recv_bytes(MAX_BODY)
                except (EOFError, OSError):
                    return
                t = time.time()
                try:
                    h = json.loads(head.decode())
                    if not isinstance(h, dict): raise ValueError("header must be a JSON object")
                    r = handle(h, body)
                    conn.send(("ok", r))
                    if a.log:
                        with open(a.log, "a") as f:
                            f.write(f"{t:.3f} {time.time() - t:.3f} {h.get('op')} ok\n")
                except Exception as exc:  # noqa: BLE001
                    conn.send(("err", f"{type(exc).__name__}: {exc}"))
        finally:
            conn.close()

    def accept_loop(path):
        if os.path.exists(path): os.unlink(path)
        lst = Listener(path, family="AF_UNIX"); os.chmod(path, 0o777)
        while True:
            c = lst.accept(); threading.Thread(target=serve, args=(c,), daemon=True).start()

    socks = [s for s in a.sock.split(",") if s]
    for s in socks:
        threading.Thread(target=accept_loop, args=(s,), daemon=True).start()
    time.sleep(1)
    print(f"[vision_server] ready {socks} tools={sorted(k for k in M if not k.endswith('_proc'))}", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
