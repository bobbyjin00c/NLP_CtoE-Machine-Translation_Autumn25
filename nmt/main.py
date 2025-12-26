# nmt/main.py

import os
import pickle
import torch

from config import PREP_DIR, RESULTS_DIR, MODEL_CONFIGS
from nmt.train_RNN import train_model

def load_data():
    with open(os.path.join(PREP_DIR, 'zh_vocab.pkl'), 'rb') as f:
        zh_vocab = pickle.load(f)
    with open(os.path.join(PREP_DIR, 'en_vocab.pkl'), 'rb') as f:
        en_vocab = pickle.load(f)
    train_data = torch.load(os.path.join(PREP_DIR, 'train.pt'))
    valid_data = torch.load(os.path.join(PREP_DIR, 'valid.pt'))
    return zh_vocab, en_vocab, train_data, valid_data

def main():
    zh_vocab, en_vocab, train_data, valid_data = load_data()

    for idx, (name, cfg) in enumerate(MODEL_CONFIGS.items(), start=1):
        exp_dir = os.path.join(RESULTS_DIR, f"experiment_{idx}_{name}")
        os.makedirs(exp_dir, exist_ok=True)

        print(f"\n======== 开始 Experiment {idx}: Model {name} ========")
        train_model(name, cfg, zh_vocab, en_vocab, train_data, valid_data, exp_dir)

if __name__ == "__main__":
    main()
