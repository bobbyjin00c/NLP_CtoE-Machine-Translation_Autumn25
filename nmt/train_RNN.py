# nmt/train_RNN.py

import os
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from torch.optim import Adam
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from tqdm import tqdm

from config import (
    DEVICE, BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE,
    CLIP_GRAD_NORM, PATIENCE, MAX_SENT_LEN,
    PAD_IDX, SOS_IDX, EOS_IDX, RNN_ATTENTION_CONFIGS
)
from RNN import Encoder, Decoder
from visualize import plot_loss, plot_bleu 

def collate_fn(batch):
    
    src, tgt = zip(*batch)
    src = pad_sequence([torch.tensor(s) for s in src], batch_first=True, padding_value=PAD_IDX)
    tgt = pad_sequence([torch.tensor(t) for t in tgt], batch_first=True, padding_value=PAD_IDX)
    src_len = torch.tensor([len(s) for s in src])
    return src, src_len, tgt

def precheck(cfg, zh_vocab, en_vocab, train_data, valid_data):
  
    assert isinstance(cfg, dict), "config must be dict"
    assert len(zh_vocab) > 0 and len(en_vocab) > 0, "vocab empty"
    assert len(train_data) > 0 and len(valid_data) > 0, "no data"
    print(" [Precheck] 配置、词表、数据加载正常")

def beam_search_decode(encoder, decoder, src, src_len, cfg, zh_vocab, en_vocab):

    beam_size = cfg['beam_size']
    with torch.no_grad():
        enc_out, enc_hidden = encoder(src, src_len)
        beams = [(0.0, [SOS_IDX], enc_hidden, [])]
        
        for _ in range(MAX_SENT_LEN):
            new_beams = []
            for score, seq, hidden, attns in beams:
                if seq[-1] == EOS_IDX:
                    new_beams.append((score, seq, hidden, attns))
                    continue
                    
                inp = torch.tensor([seq[-1]], device=DEVICE)
                out, hidden_new, attn = decoder(inp, hidden, enc_out)
                logp = torch.log_softmax(out, dim=1).squeeze(0)
                topk = logp.topk(beam_size)
                
                for lp, idx in zip(topk.values, topk.indices):
                    new_beams.append((score + lp.item(), seq + [idx.item()], hidden_new, attns + [attn]))
                    
            beams = sorted(new_beams, key=lambda x: x[0], reverse=True)[:beam_size]
            
        return beams[0][1], beams[0][3]

def greedy_decode(encoder, decoder, src, src_len):
    with torch.no_grad():
        enc_out, enc_hidden = encoder(src, src_len)
        seq, attns, hidden = [SOS_IDX], [], enc_hidden
        
        for _ in range(MAX_SENT_LEN):
            inp = torch.tensor([seq[-1]], device=DEVICE)
            out, hidden, attn = decoder(inp, hidden, enc_out)
            next_token = out.argmax(dim=1).item()
            seq.append(next_token)
            attns.append(attn)
            if next_token == EOS_IDX:
                break
                
        return seq, attns

def train_rnn_model(model_name, cfg, zh_vocab, en_vocab, train_data, valid_data, save_dir):
    

    print(">>> train_rnn_model will save into:", save_dir)
    ckpt_dir = os.path.join(save_dir, 'checkpoints')
    vis_dir = os.path.join(save_dir, 'visualizations')
 

    for d in (save_dir, ckpt_dir, vis_dir):
        os.makedirs(d, exist_ok=True)

  
    precheck(cfg, zh_vocab, en_vocab, train_data, valid_data)
    print(f" 训练RNN模型 {model_name} 配置：{cfg}")

    encoder = Encoder(
        vocab_size=len(zh_vocab),
        emb_size=cfg.get('emb_size', 512),
        hidden_size=cfg.get('hidden_size', 1024),
        rnn_type=cfg['rnn_type'],
        num_layers=cfg.get('num_layers', 2),
        dropout=cfg.get('dropout', 0.4)
    ).to(DEVICE)

    decoder = Decoder(
        vocab_size=len(en_vocab),
        emb_size=cfg.get('emb_size', 512),
        hidden_size=cfg.get('hidden_size', 1024),
        rnn_type=cfg['rnn_type'],
        attn_type=cfg['attention'],
        num_layers=cfg.get('num_layers', 2),
        dropout=cfg.get('dropout', 0.4)
    ).to(DEVICE)


    enc_opt = Adam(encoder.parameters(), lr=LEARNING_RATE)
    dec_opt = Adam(decoder.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn
    )
    valid_loader = DataLoader(
        valid_data,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn
    )


    best_bleu, no_improve = 0.0, 0
    train_losses, valid_bleus = [], []


    for epoch in range(1, NUM_EPOCHS + 1):
        encoder.train()
        decoder.train()
        total_loss = 0.0

        for src, src_len, tgt in tqdm(train_loader, desc=f"[RNN-{model_name}] Epoch {epoch}"):
            src, src_len, tgt = src.to(DEVICE), src_len.to(DEVICE), tgt.to(DEVICE)
            
            # 编码器前向传播
            enc_out, enc_hidden = encoder(src, src_len)
            dec_hidden = enc_hidden
            dec_input = tgt[:, 0]  # 初始输入 <sos>

            loss = 0.0
            # 解码器前向传播（Teacher Forcing vs Free Running）
            for t in range(1, tgt.size(1)):
                out, dec_hidden, _ = decoder(dec_input, dec_hidden, enc_out)
                loss += criterion(out, tgt[:, t])
                
                # Teacher Forcing策略
                if random.random() < cfg['teacher_forcing_ratio']:
                    dec_input = tgt[:, t]
                else:
                    dec_input = out.argmax(dim=1)

            # 反向传播和优化
            enc_opt.zero_grad()
            dec_opt.zero_grad()
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), CLIP_GRAD_NORM)
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), CLIP_GRAD_NORM)
            
            enc_opt.step()
            dec_opt.step()

            total_loss += (loss.item() / tgt.size(1))

        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"[RNN-{model_name}] Epoch {epoch} 训练 Loss: {avg_loss:.4f}")

        # 验证阶段
        encoder.eval()
        decoder.eval()
        bleu_scores = []

        for src, src_len, tgt in valid_loader:
            src, src_len, tgt = src.to(DEVICE), src_len.to(DEVICE), tgt.to(DEVICE)
            
            # 选择解码策略
            if cfg['use_beam_search']:
                pred_seq, attns = beam_search_decode(encoder, decoder, src, src_len, cfg, zh_vocab, en_vocab)
            else:
                pred_seq, attns = greedy_decode(encoder, decoder, src, src_len)


            bleu = sentence_bleu(
                [tgt[0].tolist()],
                pred_seq,
                smoothing_function=SmoothingFunction().method1
            )
            bleu_scores.append(bleu)

        avg_bleu = sum(bleu_scores) / len(bleu_scores)
        valid_bleus.append(avg_bleu)
        print(f"[RNN-{model_name}] Epoch {epoch} 验证 BLEU: {avg_bleu:.4f}")

        
        if avg_bleu > best_bleu:
            best_bleu = avg_bleu
            no_improve = 0
         
            for old_ckpt in os.listdir(ckpt_dir):
                if old_ckpt.endswith('.pt'):
                    os.remove(os.path.join(ckpt_dir, old_ckpt))
            
            # 保存新的最优checkpoint
            torch.save(
                {
                    'encoder': encoder.state_dict(),
                    'decoder': decoder.state_dict(),
                    'config': cfg,
                    'epoch': epoch,
                    'best_bleu': best_bleu
                },
                os.path.join(ckpt_dir, 'best_checkpoint.pt')
            )
            print(f" 保存最佳模型，BLEU: {best_bleu:.4f}")
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f" Early Stopping at epoch {epoch}")
                break

    # 保存可视化结果
    plot_loss(train_losses, os.path.join(vis_dir, 'loss_curve.png'))
    plot_bleu(valid_bleus, os.path.join(vis_dir, 'bleu_curve.png'))
    
    # 删除了保存注意力热力图的代码

    print(f" RNN模型 {model_name} 训练完成，结果保存在 {save_dir}")
    print(f" 最佳BLEU分数: {best_bleu:.4f}")

    return best_bleu

def main():
    """RNN训练主函数"""
    import pickle
    import torch
    from config import PREP_DIR, RNN_RESULTS_DIR, RNN_ATTENTION_CONFIGS
    
    # 加载数据
    def load_data():
        with open(os.path.join(PREP_DIR, 'zh_vocab.pkl'), 'rb') as f:
            zh_vocab = pickle.load(f)
        with open(os.path.join(PREP_DIR, 'en_vocab.pkl'), 'rb') as f:
            en_vocab = pickle.load(f)
        train_data = torch.load(os.path.join(PREP_DIR, 'train.pt'))
        valid_data = torch.load(os.path.join(PREP_DIR, 'valid.pt'))
        return zh_vocab, en_vocab, train_data, valid_data

    # 主训练流程
    zh_vocab, en_vocab, train_data, valid_data = load_data()
    
    results = {}
    for idx, (name, cfg) in enumerate(RNN_ATTENTION_CONFIGS.items(), start=1):
        exp_dir = os.path.join(RNN_RESULTS_DIR, f"experiment_{idx}_{name}")
        os.makedirs(exp_dir, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"开始 Experiment {idx}: RNN Model {name}")
        print(f"{'='*60}")
        
        best_bleu = train_rnn_model(name, cfg, zh_vocab, en_vocab, train_data, valid_data, exp_dir)
        results[name] = best_bleu

    # 打印所有模型结果
    print(f"\n{'='*60}")
    print("RNN模型训练结果汇总:")
    print(f"{'='*60}")
    for name, bleu in results.items():
        print(f"{name}: BLEU = {bleu:.4f}")

if __name__ == "__main__":
    main()