# utils/visualize_attention_transformer.py
# -*- coding: utf-8 -*-
import os
import sys
import json
import random
import pickle
import numpy as np
import torch
import cv2
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from nmt.transformer import Transformer
from nmt.config import PREP_DIR, DEVICE

matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['figure.constrained_layout.use'] = True
sns.set(style="whitegrid")

CKPT_PATH = "train_result/transformer/experiment_1_transformer_base/checkpoints/best_checkpoint.pt"
DATA_JSONL = os.path.join(os.path.dirname(PREP_DIR), "dataset", "test.jsonl")
N_SAMPLES = 10
MAX_DEC_LEN = 50
HEATMAP_H = 50
HEATMAP_W = 60

with open(os.path.join(PREP_DIR, 'zh_vocab.pkl'), 'rb') as f:
    zh_vocab = pickle.load(f)
with open(os.path.join(PREP_DIR, 'en_vocab.pkl'), 'rb') as f:
    en_vocab = pickle.load(f)

id2zh = {v: k for k, v in zh_vocab.items()}
id2en = {v: k for k, v in en_vocab.items()}

PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3

def create_mask(src, tgt=None, device='cpu'):
    src_mask = (src != PAD_IDX).unsqueeze(1).unsqueeze(2).to(device)
    if tgt is not None:
        tgt_padding_mask = (tgt != PAD_IDX).unsqueeze(1).unsqueeze(2).to(device)
        seq_len = tgt.size(1)
        nopeak_mask = torch.tril(torch.ones((seq_len, seq_len), device=device)).bool().unsqueeze(0).unsqueeze(0)
        tgt_mask = tgt_padding_mask & nopeak_mask
        return src_mask, tgt_mask
    else:
        return src_mask

def encode_sentence_simple(sentence, vocab):
    toks = sentence.strip().split()
    ids = [vocab.get(t, UNK_IDX) for t in toks]
    ids = ids + [EOS_IDX]
    return torch.tensor([ids], dtype=torch.long, device=DEVICE)

def resize_heatmap(attn_np):
    attn_copy = attn_np.astype(np.float32)
    if attn_copy.max() > 0:
        attn_copy = attn_copy / (attn_copy.max() + 1e-12)
    return cv2.resize(attn_copy, (HEATMAP_W, HEATMAP_H), interpolation=cv2.INTER_NEAREST)

def plot_heatmap(attn, src_words, tgt_words, save_path):
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(12, 8), constrained_layout=True)
    sns.heatmap(attn, xticklabels=tgt_words, yticklabels=src_words, cmap='viridis', ax=ax)
    ax.set_xlabel("Target tokens")
    ax.set_ylabel("Source tokens")
    fig.subplots_adjust(left=0.2, bottom=0.2, right=0.95, top=0.9)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)

def stitch_images(image_paths, save_path):
    imgs = [cv2.imread(p) for p in image_paths]
    if not imgs:
        return
    h = max(i.shape[0] for i in imgs)
    w_total = sum(i.shape[1] for i in imgs)
    canvas = np.zeros((h, w_total, 3), dtype=np.uint8)
    x = 0
    for img in imgs:
        h0, w0, _ = img.shape
        canvas[:h0, x:x+w0] = img
        x += w0
    cv2.imwrite(save_path, canvas)

def greedy_decode_collect_cross_attn(model, src_tensor, max_len=MAX_DEC_LEN):
    device = DEVICE
    model.eval()
    with torch.no_grad():
        src_mask = create_mask(src_tensor, device=device)
        tgt = torch.tensor([[SOS_IDX]], dtype=torch.long, device=device)
        collected_rows = []
        pred_ids = []
        for step in range(max_len):
            _, tgt_mask = create_mask(src_tensor, tgt, device=device)
            output, _, _, cross_attn_weights = model(src_tensor, tgt, src_mask, tgt_mask)
            last_layer_cross = cross_attn_weights[-1]
            cur = last_layer_cross[0, :, -1, :].cpu().numpy()
            row = np.mean(cur, axis=0)
            collected_rows.append(row)
            next_token = output[:, -1, :].argmax(dim=-1).item()
            pred_ids.append(next_token)
            tgt = torch.cat([tgt, torch.tensor([[next_token]], device=device)], dim=1)
            if next_token == EOS_IDX:
                break
        if len(collected_rows) == 0:
            cross_attn = np.zeros((1, src_tensor.size(1)), dtype=np.float32)
        else:
            cross_attn = np.vstack(collected_rows)
        return pred_ids, cross_attn

def main():
    print("Device:", DEVICE)
    assert os.path.exists(CKPT_PATH)
    assert os.path.exists(DATA_JSONL)
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    if 'model' in ckpt and 'config' in ckpt:
        cfg = ckpt['config']
        model_state = ckpt['model']
    elif 'model' in ckpt:
        cfg = {}
        model_state = ckpt['model']
    else:
        model_state = ckpt
        cfg = {}

    d_model = cfg.get('d_model', 512)
    n_layers = cfg.get('n_layers', 6)
    n_heads = cfg.get('n_heads', 8)
    d_ff = cfg.get('d_ff', 2048)
    dropout = cfg.get('dropout', 0.1)

    model = Transformer(
        src_vocab_size=len(zh_vocab),
        tgt_vocab_size=len(en_vocab),
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        max_len=100,
        dropout=dropout
    ).to(DEVICE)

    try:
        model.load_state_dict(model_state)
    except RuntimeError:
        if isinstance(ckpt, dict):
            possible = ['model', 'state_dict', 'model_state_dict']
            loaded = False
            for k in possible:
                if k in ckpt:
                    try:
                        model.load_state_dict(ckpt[k])
                        loaded = True
                        break
                    except Exception:
                        pass
            if not loaded:
                raise RuntimeError("Cannot load checkpoint.")
        else:
            raise

    model.eval()

    with open(DATA_JSONL, 'r', encoding='utf-8') as f:
        lines = [json.loads(l) for l in f if l.strip()]

    sample_items = random.sample(lines, min(N_SAMPLES, len(lines)))

    save_dir = os.path.join(os.path.dirname(CKPT_PATH), "attention")
    os.makedirs(save_dir, exist_ok=True)
    single_images = []

    for idx, item in enumerate(sample_items):
        src_text = item.get("zh", "").strip()
        if not src_text:
            continue
        src_tensor = encode_sentence_simple(src_text, zh_vocab)
        pred_ids, cross_attn = greedy_decode_collect_cross_attn(model, src_tensor, max_len=MAX_DEC_LEN)
        src_words = src_text.split()
        pred_tokens = []
        for pid in pred_ids:
            if pid in (PAD_IDX, SOS_IDX):
                continue
            if pid == EOS_IDX:
                pred_tokens.append("<eos>")
                break
            pred_tokens.append(id2en.get(pid, "<unk>"))
        if len(pred_tokens) == 0:
            pred_tokens = ["<empty>"]
        attn_resized = resize_heatmap(cross_attn)
        save_img = os.path.join(save_dir, f"sample_{idx+1}.png")
        plot_heatmap(attn_resized, src_words, pred_tokens, save_img)
        single_images.append(save_img)
        print(f"[Saved] {save_img} (src_len={len(src_words)}, tgt_len={len(pred_tokens)})")

    if single_images:
        stitch_images(single_images[:5], os.path.join(save_dir, "attention_part1.png"))
        stitch_images(single_images[5:10], os.path.join(save_dir, "attention_part2.png"))
        print("Stitched images saved in:", save_dir)
    else:
        print("No images generated.")

if __name__ == "__main__":
    main()
