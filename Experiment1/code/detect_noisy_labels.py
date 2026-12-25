"""Reproducible entry point: CLIP ViT-B/32 noisy-label detection for Experiment 1.

Usage:
    python detect_noisy_labels.py --data-dir ../Experiment1 --model-dir ../work/models/clip-vit-base-patch32 --out ../deliverable

Requires: onnxruntime, numpy, pillow, openpyxl (for xlsx). No network access is needed at run time.
The model directory must contain: config.json, preprocessor_config.json, vocab.json, merges.txt,
onnx/vision_model.onnx and onnx/text_model.onnx (from Hugging Face Xenova/clip-vit-base-patch32).
"""
import argparse, collections, csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from clip_onnx import load_sessions, encode_images, encode_texts  # noqa: E402

BASE_TEMPLATES = [
    "a photo of a {}.",
    "a blurry photo of a {}.",
    "a photo of a small {}.",
    "a photo of a large {}.",
    "a photo of a {} in the wild.",
    "a photo of the {}.",
    "a photo of many {}.",
    "a photo of a {} in a photo.",
]
# Extra descriptive prompts for classes where the bare class name is ambiguous to CLIP.
EXTRA_PROMPTS = {
    "shoji": [
        "a photo of a shoji screen.",
        "a photo of a shoji screen, a Japanese sliding paper door.",
        "a photo of shoji, Japanese paper sliding doors.",
        "a photo of a room with shoji screens.",
        "a photo of a paper screen door.",
        "a photo of shoji screens in a Japanese room.",
    ],
}
THRESHOLD = 0.02


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(HERE, "..", "Experiment1"))
    ap.add_argument("--model-dir", default=os.path.join(HERE, "..", "work", "models", "clip-vit-base-patch32"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "deliverable"))
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    args = ap.parse_args()

    data_dir = os.path.abspath(args.data_dir)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    # make the model path available to clip_onnx module
    import clip_onnx
    clip_onnx.MODEL_DIR = os.path.abspath(args.model_dir)
    clip_onnx.IMG_DIR = os.path.join(data_dir, "Experiment1_Image", "Experiment1_Image")
    clip_onnx.INFO_PATH = os.path.join(data_dir, "experiment_1_infos.json")

    infos = clip_onnx.load_infos()
    labels = sorted(set(x["annotation_cls"] for x in infos))
    images = clip_onnx.load_images(infos)
    vis, txt = load_sessions(threads=8)

    print(f"images={len(infos)} classes={len(labels)}", flush=True)
    img_f = encode_images(vis, images, batch_size=16)

    # text prototypes: mean of templates (plus extra prompts for shoji), then L2-normalise
    text_f = np.zeros((len(labels), 512), dtype=np.float32)
    for k, label in enumerate(labels):
        prompts = [t.format(label) for t in BASE_TEMPLATES] + EXTRA_PROMPTS.get(label, [])
        feats = encode_texts(txt, prompts, batch_size=64)
        proto = feats.mean(0); proto /= np.linalg.norm(proto)
        text_f[k] = proto
    print("text prototypes done", flush=True)

    sim = img_f @ text_f.T                              # cosine similarity [N, 97]
    tau = float(np.exp(2.6592))                         # CLIP learned logit scale
    z = sim * tau; z -= z.max(axis=1, keepdims=True)
    prob = np.exp(z); prob /= prob.sum(axis=1, keepdims=True)

    ann_idx = np.array([labels.index(x["annotation_cls"]) for x in infos])
    top = sim.argmax(1)
    ann_sim = sim[np.arange(len(infos)), ann_idx]
    top_sim = sim[np.arange(len(infos)), top]
    margin = top_sim - ann_sim
    rank = (sim > ann_sim[:, None]).sum(1) + 1

    # optional metadata consistency check (synset prefix in filename -> majority label)
    by_prefix = collections.defaultdict(list)
    for i, x in enumerate(infos):
        by_prefix[x["filename"].split("_")[0]].append(i)
    majority = {}
    for p, ids in by_prefix.items():
        cnt = collections.Counter(infos[i]["annotation_cls"] for i in ids)
        majority[p] = cnt.most_common(1)[0][0]

    recs = []
    for i, x in enumerate(infos):
        noisy = bool(top[i] != ann_idx[i] and margin[i] >= args.threshold)
        recs.append(dict(
            filename=x["filename"], annotated_label=x["annotation_cls"],
            clip_predicted_label=labels[top[i]], is_noisy=noisy,
            clip_top1_similarity=round(float(top_sim[i]), 6),
            annotated_similarity=round(float(ann_sim[i]), 6),
            margin=round(float(margin[i]), 6), annotated_rank=int(rank[i]),
            clip_top1_probability=round(float(prob[i, top[i]]), 6),
            annotated_probability=round(float(prob[i, ann_idx[i]]), 6),
            top5_labels=[labels[j] for j in np.argsort(-sim[i])[:5]],
            majority_label_of_synset=majority[x["filename"].split("_")[0]],
        ))
    noisy = [r for r in recs if r["is_noisy"]]
    noisy.sort(key=lambda r: -r["margin"])

    with open(os.path.join(out_dir, "all_predictions.json"), "w", encoding="utf-8") as f:
        json.dump(recs, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "all_predictions.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["filename", "annotated_label", "clip_predicted_label", "is_noisy", "clip_top1_similarity", "annotated_similarity", "margin", "annotated_rank", "clip_top1_probability", "top5_labels"])
        for r in recs:
            w.writerow([r["filename"], r["annotated_label"], r["clip_predicted_label"], int(r["is_noisy"]), r["clip_top1_similarity"], r["annotated_similarity"], r["margin"], r["annotated_rank"], r["clip_top1_probability"], "; ".join(r["top5_labels"])])
    with open(os.path.join(out_dir, "noisy_labels.json"), "w", encoding="utf-8") as f:
        json.dump([{"filename": r["filename"], "true_label": r["clip_predicted_label"], "annotated_label": r["annotated_label"], "margin": r["margin"], "annotated_rank": r["annotated_rank"]} for r in noisy], f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "noisy_labels.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["No", "filename", "true_label", "annotated_label", "clip_top1_similarity", "annotated_similarity", "margin", "annotated_rank", "clip_top1_probability"])
        for k, r in enumerate(noisy, 1):
            w.writerow([k, r["filename"], r["clip_predicted_label"], r["annotated_label"], r["clip_top1_similarity"], r["annotated_similarity"], r["margin"], r["annotated_rank"], r["clip_top1_probability"]])
    try:
        from openpyxl import Workbook
        wb = Workbook(); ws = wb.active; ws.title = "noisy_labels"
        header = ["No", "filename", "true_label", "annotated_label", "clip_top1_similarity", "annotated_similarity", "margin", "annotated_rank", "clip_top1_probability"]
        ws.append(header)
        for k, r in enumerate(noisy, 1):
            ws.append([k, r["filename"], r["clip_predicted_label"], r["annotated_label"], r["clip_top1_similarity"], r["annotated_similarity"], r["margin"], r["annotated_rank"], r["clip_top1_probability"]])
        wb.save(os.path.join(out_dir, "noisy_labels.xlsx"))
    except ImportError:
        print("openpyxl not installed: skipped xlsx")

    print(f"noisy={len(noisy)} clean={len(recs)-len(noisy)} "
          f"margin noisy min={min(r['margin'] for r in noisy):.4f} clean max={max(r['margin'] for r in recs if not r['is_noisy']):.4f}")
    print(f"results written to {out_dir}")


if __name__ == "__main__":
    main()
