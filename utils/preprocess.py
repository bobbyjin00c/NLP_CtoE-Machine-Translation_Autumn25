# preprocess.py
import os
import json
import jieba
import nltk
import pickle
import re
from tqdm import tqdm
from collections import Counter
import torch

# 检查并导入zhon，如果不存在则使用备用方案
try:
    from zhon.hanzi import punctuation as chinese_punct
    ZHON_AVAILABLE = True
except ImportError:
    chinese_punct = "，。！？；：「」『』（）【】《》"
    ZHON_AVAILABLE = False
    print(" zhon库未安装，使用内置中文标点符号")

from string import punctuation as english_punct

# 下载必要的NLTK数据
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
except:
    print(" NLTK数据下载失败，但预处理可以继续")

class TextPreprocessor:
    def __init__(self, max_len=50, min_freq=2, max_vocab_size=30000):
        self.max_len = max_len
        self.min_freq = min_freq
        self.max_vocab_size = max_vocab_size
        
        # 中文停用词
        self.chinese_stopwords = {'的', '了', '在', '是', '我', '有', '和', '就', 
                                '不', '人', '都', '一', '个', '上', '也', '很', '到', '说'}
        # 英文停用词
        self.english_stopwords = set(['the', 'a', 'an', 'in', 'on', 'at', 'to', 'for', 'of', 'and', 'is', 'are'])
    
    def clean_text(self, text, language):
        """文本清洗"""
        if language == 'chinese':
            # 中文清洗：保留中文、英文、数字和基本标点
            text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s，。！？；：]', '', text)
        else:  # english
            # 英文清洗：转换为小写，处理缩写
            text = text.lower()
            contractions = {
                "won't": "will not", "can't": "cannot", "n't": " not",
                "'re": " are", "'s": " is", "'d": " would",
                "'ll": " will", "'t": " not", "'ve": " have", "'m": " am"
            }
            for cont, expanded in contractions.items():
                text = text.replace(cont, expanded)
            text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def tokenize(self, text, language):
        """分词"""
        text = self.clean_text(text, language)
        
        if language == 'chinese':
            # 中文分词
            tokens = list(jieba.cut(text))
            # 过滤停用词和单字
            tokens = [token for token in tokens if len(token) > 0 and token not in self.chinese_stopwords]
        else:
            # 英文分词
            tokens = nltk.word_tokenize(text) if nltk.data.find('tokenizers/punkt') else text.split()
            tokens = [token for token in tokens if token not in self.english_stopwords and len(token) > 1]
        
        return tokens[:self.max_len]  # 限制最大长度
    
    def build_vocab(self, tokenized_data, language):
        """构建词表"""
        counter = Counter()
        for tokens in tokenized_data:
            counter.update(tokens)
        
        print(f"\n {language} 词表统计:")
        print(f"总词数: {len(counter)}")
        print(f"最高频词: {counter.most_common(10)}")
        
        # 特殊标记
        special_tokens = {'<pad>': 0, '<sos>': 1, '<eos>': 2, '<unk>': 3}
        vocab = special_tokens.copy()
        
        # 按频率添加词汇
        sorted_words = [word for word, freq in counter.most_common() 
                       if freq >= self.min_freq and len(vocab) < self.max_vocab_size]
        
        for word in sorted_words:
            vocab[word] = len(vocab)
        
        print(f"最终词表大小: {len(vocab)}")
        return vocab

def preprocess_dataset():
    """预处理主函数"""
    preprocessor = TextPreprocessor(max_len=50, min_freq=2, max_vocab_size=30000)
    
    # 数据集文件
    datasets = {
        'train': 'train_10k.jsonl',
        'valid': 'valid.jsonl', 
        'test': 'test.jsonl',
    }
    
    # 存储处理后的数据
    processed_data = {}
    
    print(" 开始预处理数据集...")
    
    for split, filename in datasets.items():
        print(f"\n处理 {split} 数据集...")
        zh_sentences, en_sentences = [], []
        zh_tokens_list, en_tokens_list = [], []
        
        filepath = os.path.join('dataset', filename)
        if not os.path.exists(filepath):
            print(f" 文件不存在: {filepath}，跳过")
            continue
            
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
        for line in tqdm(lines, desc=f"Processing {filename}"):
            try:
                item = json.loads(line.strip())
                zh_text = item.get('zh', '')
                en_text = item.get('en', '')
                
                if zh_text and en_text:
                    # 分词
                    zh_tokens = preprocessor.tokenize(zh_text, 'chinese')
                    en_tokens = preprocessor.tokenize(en_text, 'english')
                    
                    # 长度过滤
                    if 1 <= len(zh_tokens) <= preprocessor.max_len and 1 <= len(en_tokens) <= preprocessor.max_len:
                        zh_sentences.append(zh_text)
                        en_sentences.append(en_text)
                        zh_tokens_list.append(zh_tokens)
                        en_tokens_list.append(en_tokens)
                        
            except Exception as e:
                continue
        
        processed_data[split] = {
            'zh_texts': zh_sentences,
            'en_texts': en_sentences,
            'zh_tokens': zh_tokens_list,
            'en_tokens': en_tokens_list
        }
        
        print(f" {split} 数据集: {len(zh_tokens_list)} 个样本")
    
    # 构建词表（基于训练集）
    print("\n 构建词表...")
    zh_vocab = preprocessor.build_vocab(processed_data['train']['zh_tokens'], "中文")
    en_vocab = preprocessor.build_vocab(processed_data['train']['en_tokens'], "英文")
    
    # 编码数据集（适配模型输入格式）
    print("\n 编码数据集...")
    encoded_datasets = {}
    
    for split, data in processed_data.items():
        encoded_pairs = []
        
        for zh_tokens, en_tokens in zip(data['zh_tokens'], data['en_tokens']):
            # 中文编码：添加EOS
            zh_encoded = [zh_vocab.get(token, zh_vocab['<unk>']) for token in zh_tokens]
            zh_encoded.append(zh_vocab['<eos>'])  # 添加EOS标记
            
            # 英文编码：添加SOS和EOS（适配teacher forcing）
            en_encoded = [en_vocab['<sos>']]  # 开始标记
            en_encoded.extend([en_vocab.get(token, en_vocab['<unk>']) for token in en_tokens])
            en_encoded.append(en_vocab['<eos>'])  # 结束标记
            
            # 关键修改：只保存 (source, target) 对，移除特征信息
            encoded_pairs.append((zh_encoded, en_encoded))
        
        encoded_datasets[split] = encoded_pairs
        print(f" {split} 编码完成: {len(encoded_pairs)} 个样本")
    
    # 保存预处理结果
    save_preprocessed_data(encoded_datasets, zh_vocab, en_vocab, preprocessor)
    
    return encoded_datasets, zh_vocab, en_vocab

def save_preprocessed_data(encoded_datasets, zh_vocab, en_vocab, preprocessor):
    """保存预处理数据"""
    os.makedirs('preprocessed', exist_ok=True)
    
    # 保存词表
    with open('preprocessed/zh_vocab.pkl', 'wb') as f:
        pickle.dump(zh_vocab, f)
    with open('preprocessed/en_vocab.pkl', 'wb') as f:
        pickle.dump(en_vocab, f)
    
    # 保存编码后的数据集
    for split, data in encoded_datasets.items():
        torch.save(data, f'preprocessed/{split}.pt')
        print(f" 保存 {split}.pt: {len(data)} 个样本")
    
    # 保存预处理统计信息
    stats = {
        'zh_vocab_size': len(zh_vocab),
        'en_vocab_size': len(en_vocab),
        'dataset_sizes': {k: len(v) for k, v in encoded_datasets.items()},
        'max_sentence_length': preprocessor.max_len,
        'min_frequency': preprocessor.min_freq
    }
    
    with open('preprocessed/preprocessing_stats.json', 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    
    print("\n 预处理完成！")
    print(f" 统计信息: {stats}")

def test_data_compatibility():
    """测试数据兼容性"""
    try:
        # 测试加载
        with open('preprocessed/zh_vocab.pkl', 'rb') as f:
            zh_vocab = pickle.load(f)
        with open('preprocessed/en_vocab.pkl', 'rb') as f:
            en_vocab = pickle.load(f)
        train_data = torch.load('preprocessed/train.pt')
        
        # 测试数据格式
        sample = train_data[0]
        assert len(sample) == 2, "数据格式应为 (src, tgt)"
        assert isinstance(sample[0], list), "源语言应为列表"
        assert isinstance(sample[1], list), "目标语言应为列表"
        
        print(" 数据格式兼容性测试通过")
        print(f" 样本格式: 源语言长度={len(sample[0])}, 目标语言长度={len(sample[1])}")
        
    except Exception as e:
        print(f" 数据兼容性测试失败: {e}")

if __name__ == "__main__":
    # 运行预处理
    encoded_datasets, zh_vocab, en_vocab = preprocess_dataset()
    
    # 测试兼容性
    test_data_compatibility()