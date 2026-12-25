"""CLIP ViT-B/32 zero-shot inference using ONNX Runtime (CPU) + pure-Python tokenizer.

Reads ONNX files exported from Hugging Face `Xenova/clip-vit-base-patch32`.
Image preprocessing follows CLIPFeatureExtractor: resize shortest edge to 224 with
bicubic interpolation, center crop 224x224, rescale 1/255, normalize with CLIP
mean/std, NCHW float32.
"""
import json, os, sys, time
import numpy as np
from PIL import Image
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from clip_tokenizer import SimpleTokenizer

MODEL_DIR = os.path.join(HERE, "models", "clip-vit-base-patch32")
IMG_DIR = os.path.join(HERE, "..", "Experiment1", "Experiment1_Image", "Experiment1_Image")
INFO_PATH = os.path.join(HERE, "..", "Experiment1", "experiment_1_infos.json")
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)
SIZE = 224


def preprocess(img):
    """Resize shortest edge to 224 (bicubic), center crop, normalize."""
    w, h = img.size
    if w < h:
        new_w, new_h = SIZE, int(round(h * SIZE / w))
    else:
        new_w, new_h = int(round(w * SIZE / h)), SIZE
    img = img.resize((new_w, new_h), Image.BICUBIC)
    left = (new_w - SIZE) // 2
    top = (new_h - SIZE) // 2
    img = img.crop((left, top, left + SIZE, top + SIZE))
    x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    x = (x - MEAN) / STD
    return x


def load_sessions(threads=8):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    vis = ort.InferenceSession(os.path.join(MODEL_DIR, "onnx", "vision_model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    txt = ort.InferenceSession(os.path.join(MODEL_DIR, "onnx", "text_model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    return vis, txt


def encode_images(vis, images, batch_size=16):
    """images: list of PIL RGB images -> L2-normalized float32 [N, 512]."""
    inp = vis.get_inputs()[0].name
    out = vis.get_outputs()[0].name
    feats = []
    t0 = time.time()
    for i in range(0, len(images), batch_size):
        batch = np.stack([preprocess(im) for im in images[i:i + batch_size]])
        f = vis.run([out], {inp: batch})[0]
        feats.append(f)
        if (i // batch_size) % 4 == 0:
            print(f"vision {i + len(batch)}/{len(images)} ({time.time() - t0:.1f}s)", flush=True)
    f = np.concatenate(feats, axis=0).astype(np.float32)
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    return f


def encode_texts(txt, texts, batch_size=64):
    tok = SimpleTokenizer.from_files(MODEL_DIR)
    ids = np.array(tok.encode_padded(texts), dtype=np.int64)
    inp_names = [x.name for x in txt.get_inputs()]
    out = txt.get_outputs()[0].name
    feats = []
    for i in range(0, len(ids), batch_size):
        feed = {inp_names[0]: ids[i:i + batch_size]}
        if len(inp_names) > 1:
            feed[inp_names[1]] = np.ones_like(ids[i:i + batch_size], dtype=np.int64)
        f = txt.run([out], feed)[0]
        feats.append(f)
    f = np.concatenate(feats, axis=0).astype(np.float32)
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    return f


def load_infos():
    with open(INFO_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_images(infos):
    imgs = []
    for x in infos:
        p = os.path.join(IMG_DIR, x["filename"])
        im = Image.open(p).convert("RGB")
        imgs.append(im)
    return imgs
