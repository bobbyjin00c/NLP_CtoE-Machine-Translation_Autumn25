# nmt/train_transformer.py

import os
import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from torch.optim import Adam
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from tqdm import tqdm

from config import (
    DEVICE, BATCH_SIZE, NUM_EPOCHS, CLIP_GRAD_NORM, PATIENCE, MAX_SENT_LEN,
    PAD_IDX, SOS_IDX, EOS_IDX, TRANSFORMER_CONFIGS, PREP_DIR, TRANSFORMER_RESULTS_DIR
)
from transformer import Transformer
from visualize import plot_loss, plot_bleu  # 保留可视化

def collate_fn(batch):
  
    src_list, tgt_list = zip(*batch)
    src_lens = torch.tensor([len(s) for s in src_list], dtype=torch.long)
    tgt_lens = torch.tensor([len(t) for t in tgt_list], dtype=torch.long)

    src = pad_sequence([torch.tensor(s, dtype=torch.long) for s in src_list],
                       batch_first=True, padding_value=PAD_IDX)
    tgt = pad_sequence([torch.tensor(t, dtype=torch.long) for t in tgt_list],
                       batch_first=True, padding_value=PAD_IDX)

    return src, src_lens, tgt

def create_mask(src, tgt=None, device='cpu'):
    # src: [batch, src_len]
    src_mask = (src != PAD_IDX).unsqueeze(1).unsqueeze(2).to(device)  # [batch,1,1,src_len]
    if tgt is not None:
        tgt = tgt
        tgt_padding_mask = (tgt != PAD_IDX).unsqueeze(1).unsqueeze(2).to(device)  # [batch,1,1,tgt_len]
        seq_len = tgt.size(1)
        nopeak_mask = torch.tril(torch.ones((seq_len, seq_len), device=device)).bool().unsqueeze(0).unsqueeze(0)  # [1,1,tgt_len,tgt_len]
        tgt_mask = tgt_padding_mask & nopeak_mask  # [batch,1,tgt_len,tgt_len]
        return src_mask, tgt_mask
    else:
        return src_mask

def precheck(cfg, zh_vocab, en_vocab, train_data, valid_data):
    assert isinstance(cfg, dict), "config must be dict"
    assert len(zh_vocab) > 0 and len(en_vocab) > 0, "vocab empty"
    assert len(train_data) > 0 and len(valid_data) > 0, "no data"
    print(" [Precheck] 配置、词表、数据加载正常")

def greedy_decode_transformer(model, src, src_mask, max_len=50):
    """贪心解码，batch_first"""
    model.eval()
    device = src.device
    with torch.no_grad():
        enc_output, _ = model.encoder(src, src_mask)
        batch_size = src.size(0)
        tgt = torch.ones(batch_size, 1, dtype=torch.long, device=device).fill_(SOS_IDX)

        for i in range(max_len - 1):
            if tgt.size(1) > 1:
                _, tgt_mask = create_mask(src, tgt, device=device)
            else:
                tgt_mask = (tgt != PAD_IDX).unsqueeze(1).unsqueeze(2).to(device)

            output, _, _, _ = model(src, tgt, src_mask, tgt_mask)
            next_word = output[:, -1, :].argmax(dim=-1, keepdim=True)  # [batch,1]
            tgt = torch.cat([tgt, next_word], dim=1)

            if (next_word == EOS_IDX).all():
                break
        return tgt

def get_learning_rate(step, d_model, warmup_steps=4000):
    if step == 0:
        step = 1
    return d_model ** (-0.5) * min(step ** (-0.5), step * warmup_steps ** (-1.5))

class TransformerTrainer:
    def __init__(self, model, config, zh_vocab_size, en_vocab_size):
        self.model = model
        self.config = config
        self.zh_vocab_size = zh_vocab_size
        self.en_vocab_size = en_vocab_size

        self.optimizer = Adam(
            model.parameters(),
            lr=config.get('learning_rate', 5e-4),
            betas=(0.9, 0.98),
            eps=1e-9
        )

        self.criterion = nn.CrossEntropyLoss(
            ignore_index=PAD_IDX,
            label_smoothing=config.get('label_smoothing', 0.0)
        )

        self.train_losses = []
        self.valid_bleus = []
        self.best_bleu = 0.0
        self.no_improve = 0
        self.step = 0

    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0.0

        for batch_idx, (src, src_len, tgt) in enumerate(tqdm(train_loader, desc="Training")):
            src = src.to(DEVICE)
            tgt = tgt.to(DEVICE)

            # 使用 tgt[:, :-1] 作为解码器输入
            src_mask, tgt_mask = create_mask(src, tgt[:, :-1], device=DEVICE)

            output, _, _, _ = self.model(src, tgt[:, :-1], src_mask, tgt_mask)
            # output: [batch, tgt_len-1, vocab]
            loss = self.criterion(output.contiguous().view(-1, self.en_vocab_size),
                                  tgt[:, 1:].contiguous().view(-1))

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), CLIP_GRAD_NORM)

            # update lr
            lr = get_learning_rate(self.step, self.config['d_model'], self.config.get('warmup_steps', 4000))
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr

            self.optimizer.step()
            self.step += 1
            total_loss += loss.item()

            # debug 打印第一批 shapes
            if self.step == 1:
                print(f"[DEBUG] train batch shapes: src {src.shape} tgt_in {tgt[:, :-1].shape} src_mask {src_mask.shape} tgt_mask {tgt_mask.shape} output {output.shape}")

        return total_loss / len(train_loader)

    def validate(self, valid_loader):
        self.model.eval()
        bleu_scores = []

        for src, src_len, tgt in tqdm(valid_loader, desc="Validating"):
            src = src.to(DEVICE)
            tgt = tgt.to(DEVICE)

            src_mask = create_mask(src, device=DEVICE)

            pred_seq = greedy_decode_transformer(self.model, src, src_mask, MAX_SENT_LEN)

            def clean_sequence(seq):
                if isinstance(seq, torch.Tensor):
                    seq = seq.squeeze().tolist()
                if not isinstance(seq, list):
                    seq = [seq]
                if EOS_IDX in seq:
                    eos_pos = seq.index(EOS_IDX)
                    seq = seq[:eos_pos]
                seq = [token for token in seq if token not in [PAD_IDX, SOS_IDX, EOS_IDX]]
                return seq

            reference = clean_sequence(tgt[0])
            hypothesis = clean_sequence(pred_seq[0])

            if len(reference) > 0 and len(hypothesis) > 0:
                try:
                    bleu = sentence_bleu([reference], hypothesis, smoothing_function=SmoothingFunction().method1)
                    bleu_scores.append(bleu)
                except Exception:
                    bleu_scores.append(0.0)
            else:
                bleu_scores.append(0.0)

        return sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0.0

def train_transformer_model(model_name, cfg, zh_vocab, en_vocab, train_data, valid_data, save_dir):
    print(">>> train_transformer_model will save into:", save_dir)
    ckpt_dir = os.path.join(save_dir, 'checkpoints')
    vis_dir = os.path.join(save_dir, 'visualizations')

    for d in (save_dir, ckpt_dir, vis_dir):
        os.makedirs(d, exist_ok=True)

    precheck(cfg, zh_vocab, en_vocab, train_data, valid_data)
    print(f" 训练Transformer模型 {model_name} 配置：{cfg}")

    model = Transformer(
        src_vocab_size=len(zh_vocab),
        tgt_vocab_size=len(en_vocab),
        d_model=cfg['d_model'],
        n_layers=cfg['n_layers'],
        n_heads=cfg['n_heads'],
        d_ff=cfg['d_ff'],
        max_len=MAX_SENT_LEN,
        dropout=cfg['dropout']
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f" 模型参数总量: {total_params:,}")

    trainer = TransformerTrainer(model, cfg, len(zh_vocab), len(en_vocab))

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    valid_loader = DataLoader(valid_data, batch_size=1, shuffle=False, collate_fn=collate_fn)

    for epoch in range(1, NUM_EPOCHS + 1):
        avg_loss = trainer.train_epoch(train_loader)
        trainer.train_losses.append(avg_loss)
        print(f"[{model_name}] Epoch {epoch} 训练 Loss: {avg_loss:.4f}")

        avg_bleu = trainer.validate(valid_loader)
        trainer.valid_bleus.append(avg_bleu)
        print(f"[{model_name}] Epoch {epoch} 验证 BLEU: {avg_bleu:.4f}")

        if avg_bleu > trainer.best_bleu:
            trainer.best_bleu = avg_bleu
            trainer.no_improve = 0

            for old_ckpt in os.listdir(ckpt_dir):
                if old_ckpt.endswith('.pt'):
                    os.remove(os.path.join(ckpt_dir, old_ckpt))

            torch.save({
                'model': model.state_dict(),
                'config': cfg,
                'epoch': epoch,
                'best_bleu': trainer.best_bleu,
                'step': trainer.step
            }, os.path.join(ckpt_dir, 'best_checkpoint.pt'))
            print(f" 保存最佳模型，BLEU: {trainer.best_bleu:.4f}")
        else:
            trainer.no_improve += 1
            if trainer.no_improve >= PATIENCE:
                print(f" Early Stopping at epoch {epoch}")
                break

    plot_loss(trainer.train_losses, os.path.join(vis_dir, 'loss_curve.png'))
    plot_bleu(trainer.valid_bleus, os.path.join(vis_dir, 'bleu_curve.png'))

    print(f" Transformer模型 {model_name} 训练完成，结果保存在 {save_dir}")
    return trainer.best_bleu

def main():
    import pickle
    from config import PREP_DIR, TRANSFORMER_RESULTS_DIR, TRANSFORMER_CONFIGS

    def load_data():
        with open(os.path.join(PREP_DIR, 'zh_vocab.pkl'), 'rb') as f:
            zh_vocab = pickle.load(f)
        with open(os.path.join(PREP_DIR, 'en_vocab.pkl'), 'rb') as f:
            en_vocab = pickle.load(f)
        train_data = torch.load(os.path.join(PREP_DIR, 'train.pt'))
        valid_data = torch.load(os.path.join(PREP_DIR, 'valid.pt'))
        return zh_vocab, en_vocab, train_data, valid_data

    zh_vocab, en_vocab, train_data, valid_data = load_data()

    results = {}
    for idx, (name, cfg) in enumerate(TRANSFORMER_CONFIGS.items(), start=1):
        exp_dir = os.path.join(TRANSFORMER_RESULTS_DIR, f"experiment_{idx}_{name}")
        os.makedirs(exp_dir, exist_ok=True)
        ckpt_dir = os.path.join(exp_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True) 

        print(f"\n{'='*60}")
        print(f"开始 Experiment {idx}: Transformer Model {name}")
        print(f"{'='*60}")

        best_bleu = train_transformer_model(name, cfg, zh_vocab, en_vocab, train_data, valid_data, exp_dir)
        results[name] = best_bleu

    print(f"\n{'='*60}")
    print("Transformer模型训练结果汇总:")
    print(f"{'='*60}")
    for name, bleu in results.items():
        print(f"{name}: BLEU = {bleu:.4f}")

if __name__ == "__main__":
    main()
