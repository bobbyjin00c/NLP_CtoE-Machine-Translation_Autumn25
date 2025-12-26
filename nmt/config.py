# nmt/config.py
import os
import torch

# —— 绝对路径定位项目根目录 ——
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
# 绝对路径的 preprocessed 与 train_result 目录
PREP_DIR    = os.path.join(PROJECT_ROOT, 'preprocessed')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'train_result')

# 新增专门的输出目录
RNN_RESULTS_DIR = os.path.join(RESULTS_DIR, 'rnn')
TRANSFORMER_RESULTS_DIR = os.path.join(RESULTS_DIR, 'transformer')

# 确保所有目录存在
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(RNN_RESULTS_DIR, exist_ok=True)
os.makedirs(TRANSFORMER_RESULTS_DIR, exist_ok=True)

# 设备
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 全局训练参数
NUM_EPOCHS     = 30
BATCH_SIZE     = 64
LEARNING_RATE  = 5e-5
CLIP_GRAD_NORM = 1.0
PATIENCE       = 5
MAX_SENT_LEN   = 100

# RNN+Attention 模型配置
RNN_ATTENTION_CONFIGS = {
    # GRU + 不同注意力机制
    "GRU_dot": {
        "rnn_type": "GRU",
        "attention": "dot",
        "teacher_forcing_ratio": 0.7,
        "use_beam_search": False,
        "beam_size": 1,
        "num_layers": 2,
        "dropout": 0.4,
        "emb_size": 512,
        "hidden_size": 1024
    },
    "GRU_additive": {
        "rnn_type": "GRU", 
        "attention": "additive",
        "teacher_forcing_ratio": 0.3,
        "use_beam_search": True,
        "beam_size": 8,
        "num_layers": 2,
        "dropout": 0.5,
        "emb_size": 512,
        "hidden_size": 1024
    },
    "GRU_multiplicative": {
        "rnn_type": "GRU",
        "attention": "multiplicative", 
        "teacher_forcing_ratio": 0.5,
        "use_beam_search": True,
        "beam_size": 4,
        "num_layers": 2,
        "dropout": 0.4,
        "emb_size": 512,
        "hidden_size": 1024
    },
    
    # LSTM + 不同注意力机制
    "LSTM_dot": {
        "rnn_type": "LSTM",
        "attention": "dot",
        "teacher_forcing_ratio": 0.7,
        "use_beam_search": False,
        "beam_size": 1,
        "num_layers": 2,
        "dropout": 0.4,
        "emb_size": 512,
        "hidden_size": 1024
    },
    "LSTM_additive": {
        "rnn_type": "LSTM",
        "attention": "additive",
        "teacher_forcing_ratio": 0.3, 
        "use_beam_search": True,
        "beam_size": 8,
        "num_layers": 2,
        "dropout": 0.5,
        "emb_size": 512,
        "hidden_size": 1024
    },
    "LSTM_multiplicative": {
        "rnn_type": "LSTM",
        "attention": "multiplicative",
        "teacher_forcing_ratio": 0.5,
        "use_beam_search": True,
        "beam_size": 4,
        "num_layers": 2,
        "dropout": 0.4,
        "emb_size": 512,
        "hidden_size": 1024
    }
}

# Transformer 模型配置
TRANSFORMER_CONFIGS = {
    "transformer_base": {
        "model_type": "transformer",
        "d_model": 512,
        "n_layers": 6,
        "n_heads": 8,
        "d_ff": 2048,
        "dropout": 0.1,
        "learning_rate": 5e-4,
        "warmup_steps": 4000,
        "label_smoothing": 0.1
    },
    "transformer_large": {
        "model_type": "transformer", 
        "d_model": 1024,
        "n_layers": 6,
        "n_heads": 16,
        "d_ff": 4096,
        "dropout": 0.2,
        "learning_rate": 1e-4,
        "warmup_steps": 8000,
        "label_smoothing": 0.1
    }
}

# 词表特殊标志
PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3