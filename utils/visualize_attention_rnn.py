import os, sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.append(PROJECT_ROOT)

import json
import random
import torch
import torch.nn.functional as F
import numpy as np

import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import cv2   

matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

matplotlib.rcParams['figure.constrained_layout.use'] = True

from nmt.RNN import Encoder, Decoder
from nmt.config import PREP_DIR, RNN_RESULTS_DIR, DEVICE

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

CHECKPOINTS = {
    "GRU_dot": os.path.join(RNN_RESULTS_DIR, "experiment_1_GRU_dot", "checkpoints", "best_checkpoint.pt"),
    "GRU_additive": os.path.join(RNN_RESULTS_DIR, "experiment_2_GRU_additive", "checkpoints", "best_checkpoint.pt"),
    "GRU_multiplicative": os.path.join(RNN_RESULTS_DIR, "experiment_3_GRU_multiplicative", "checkpoints", "best_checkpoint.pt"),
    "LSTM_dot": os.path.join(RNN_RESULTS_DIR, "experiment_4_LSTM_dot", "checkpoints", "best_checkpoint.pt"),
    "LSTM_additive": os.path.join(RNN_RESULTS_DIR, "experiment_5_LSTM_additive", "checkpoints", "best_checkpoint.pt"),
    "LSTM_multiplicative": os.path.join(RNN_RESULTS_DIR, "experiment_6_LSTM_multiplicative", "checkpoints", "best_checkpoint.pt"),
}

N_SAMPLES = 10
HEATMAP_H = 50          
HEATMAP_W = 60          


import pickle
with open(os.path.join(PREP_DIR, 'zh_vocab.pkl'), 'rb') as f:
    zh_vocab = pickle.load(f)
with open(os.path.join(PREP_DIR, 'en_vocab.pkl'), 'rb') as f:
    en_vocab = pickle.load(f)

id2zh = {v: k for k, v in zh_vocab.items()}
id2en = {v: k for k, v in en_vocab.items()}

PAD, SOS, EOS, UNK = 0, 1, 2, 3

VALID_JSONL = os.path.join(os.path.dirname(PREP_DIR), "dataset", "valid.jsonl")

with open(VALID_JSONL, "r", encoding="utf-8") as f:
    data_lines = [json.loads(line) for line in f]

sample_data = random.sample(data_lines, N_SAMPLES)

def encode_sentence(sentence, vocab):
    tokens = sentence.strip().split()
    ids = [vocab.get(tok, UNK) for tok in tokens]
    return torch.tensor([ids], dtype=torch.long, device=DEVICE)

def resize_heatmap(attn):
    attn_np = attn.copy()
    return cv2.resize(attn_np, (HEATMAP_W, HEATMAP_H), interpolation=cv2.INTER_NEAREST)


# Greedy Decode + attention collection
def greedy_decode(encoder, decoder, src_tensor):
    encoder.eval()
    decoder.eval()

    src_len = torch.tensor([src_tensor.size(1)], device=DEVICE)

    with torch.no_grad():
        enc_outputs, enc_hidden = encoder(src_tensor, src_len)

        if isinstance(enc_hidden, tuple):  # LSTM
            hidden = (enc_hidden[0], enc_hidden[1])
        else:
            hidden = enc_hidden

        dec_input = torch.tensor([SOS], device=DEVICE)

        attn_list = []
        generated_tokens = []

        for _ in range(100):
            output, hidden, attn_w = decoder(dec_input, hidden, enc_outputs)

            attn_list.append(attn_w.squeeze(0).cpu().numpy())
            top1 = output.argmax(1)
            token = top1.item()

            if token == EOS:
                break

            generated_tokens.append(token)
            dec_input = top1

        return generated_tokens, np.array(attn_list)


import cv2

def plot_heatmap(attn_matrix, src_words, tgt_words, save_path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(attn_matrix, cmap="viridis",
                xticklabels=src_words, yticklabels=tgt_words)
    plt.xlabel("Source")
    plt.ylabel("Target")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def stitch_images(image_paths, save_path):
    imgs = [cv2.imread(p) for p in image_paths]

    h = max(i.shape[0] for i in imgs)
    w_total = sum(i.shape[1] for i in imgs)

    canvas = np.zeros((h, w_total, 3), dtype=np.uint8)

    x = 0
    for img in imgs:
        h0, w0, _ = img.shape
        canvas[:h0, x:x+w0] = img
        x += w0

    cv2.imwrite(save_path, canvas)


def main():

    print(f"Device = {DEVICE}")

    for model_name, ckpt_path in CHECKPOINTS.items():
        print(f"\n=== 可视化模型：{model_name} ===")
        assert os.path.exists(ckpt_path), f"❌ 未找到 checkpoint：{ckpt_path}"

        exp_dir = os.path.dirname(os.path.dirname(ckpt_path))
        save_dir = os.path.join(exp_dir, "attention")
        os.makedirs(save_dir, exist_ok=True)

        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        config = ckpt["config"]

        encoder = Encoder(
            vocab_size=len(zh_vocab),
            emb_size=config["emb_size"],
            hidden_size=config["hidden_size"],
            rnn_type=config["rnn_type"],
            num_layers=config["num_layers"]
        ).to(DEVICE)

        decoder = Decoder(
            vocab_size=len(en_vocab),
            emb_size=config["emb_size"],
            hidden_size=config["hidden_size"],
            rnn_type=config["rnn_type"],
            attn_type=config["attention"],
            num_layers=config["num_layers"]
        ).to(DEVICE)

        encoder.load_state_dict(ckpt["encoder"])
        decoder.load_state_dict(ckpt["decoder"])

        single_images = []

        for idx, item in enumerate(sample_data):
            zh_sentence = item["zh"]
            src_tensor = encode_sentence(zh_sentence, zh_vocab)

            generated, attn = greedy_decode(encoder, decoder, src_tensor)

            attn_resized = resize_heatmap(attn)

            src_words = zh_sentence.split()
            tgt_words = [id2en.get(t, "<unk>") for t in generated]

            save_img = os.path.join(save_dir, f"sample_{idx+1}.png")
            plot_heatmap(attn_resized, src_words, tgt_words, save_img)
            single_images.append(save_img)

        stitch_images(single_images[:5], os.path.join(save_dir, "attention_part1.png"))

        stitch_images(single_images[5:], os.path.join(save_dir, "attention_part2.png"))

        print(f"✔ 模型 {model_name} attention 可视化完成：{save_dir}")


if __name__ == "__main__":
    main()
