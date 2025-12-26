# Chinese-to-English Machine Translation

## 1. Project Overview
This project mainly implements:
1. Chinese-English machine translation experiments using RNN (GRU/LSTM) and Transformer.
2. Attention visualization and analysis.
3. training strategies for understanding model performance and identifying optimal configurations.

---

## 2. Directory Structure
```py

project_root/
├── dataset/                    # Original datasets
├── preprocessed/               # Preprocessed datasets 
├── train_result/              
│   ├── rnn/                    # RNN model results
│   │   ├── attention/          # Attention heatmaps
│   │   ├── checkpoints/        # Best model checkpoints
│   │   └── visualization/      # Loss and BLEU curves
│   └── transformer/            # Transformer model results
│       ├── attention/
│       ├── checkpoints/
│       └── visualization/
├── nmt/                        
│   ├── config.py               # Configuration file
│   ├── rnn.py                  
│   ├── train_rnn.py            # RNN training script
│   ├── transformer.py          
│   ├── train_transformer.py    # Transformer training script
│   └── visualize.py            
├── utils/                      
│   ├── preprocess.py           # Data preprocessing
│   ├── attention_vis_rnn.py    # RNN attention visualization
│   └── attention_vis_transformer.py # Transformer attention visualization
├── requirements.txt           
└── README.md                   

```
---
## 3. Usage Instructions
### 3.1 Install Environment
```bash
pip install -r requirements.txt
```

### 3.2 Prepare Dataset
Preprocess the data (tokenization and vocabulary generation):
```bash
python utils/preprocess.py
```
- Output files will be stored in preprocessed/.

### 3.3 Train Models
**RNN Training**
```bash
python nmt/train_rnn.py
```
- Results saved in train_result/rnn/
- Includes attention heatmaps, loss curves, BLEU curves, and best checkpoint.

**Transformer Training**
```bash
python nmt/train_transformer.py
```
- Results saved in train_result/transformer/
- Includes attention heatmaps, loss curves, BLEU curves, and best checkpoint.

### 3.4 Attention Visualization
**RNN Attention**
```bash
python utils/visualize_attention_rnn.py
```

**Transformer Attention**
```bash
python utils/visualize_attention_transformer.py
```
- Generates heatmaps and concatenated images for easy analysis of source–target word alignment.

