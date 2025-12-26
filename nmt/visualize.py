# nmt/visualize.py

import matplotlib.pyplot as plt
import seaborn as sns
import torch
import matplotlib as mpl

plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans'] 
plt.rcParams['axes.unicode_minus'] = False

def plot_loss(losses, path):
    """Plot training loss curve"""
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(losses)+1), losses, marker='o', linewidth=2, markersize=4)
    plt.title("Training Loss Curve", fontsize=14, fontweight='bold')
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f" Loss curve saved: {path}")

def plot_bleu(bleu_scores, path):
    """Plot validation BLEU scores"""
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(bleu_scores)+1), bleu_scores, marker='s', linewidth=2, markersize=4, color='green')
    plt.title("Validation BLEU Score", fontsize=14, fontweight='bold')
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("BLEU Score", fontsize=12)
    plt.grid(True, alpha=0.3)
    
    if bleu_scores:
        max_bleu = max(bleu_scores)
        max_epoch = bleu_scores.index(max_bleu) + 1
        plt.annotate(f'Max: {max_bleu:.4f}', 
                     xy=(max_epoch, max_bleu), 
                     xytext=(max_epoch, max_bleu + 0.01),
                     arrowprops=dict(arrowstyle='->', color='red'),
                     ha='center')
    
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f" BLEU curve saved: {path}")

def plot_training_summary(train_losses, valid_bleus, path):
    """Plot combined training summary (loss + BLEU)"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Plot loss
    ax1.plot(range(1, len(train_losses)+1), train_losses, marker='o', linewidth=2, color='blue', label='Training Loss')
    ax1.set_title("Training Loss", fontsize=14, fontweight='bold')
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot BLEU
    ax2.plot(range(1, len(valid_bleus)+1), valid_bleus, marker='s', linewidth=2, color='green', label='BLEU Score')
    ax2.set_title("Validation BLEU Score", fontsize=14, fontweight='bold')
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("BLEU Score")
    ax2.grid(True, alpha=0.3)
    
    # Add max BLEU annotation
    if valid_bleus:
        max_bleu = max(valid_bleus)
        max_epoch = valid_bleus.index(max_bleu) + 1
        ax2.annotate(f'Max BLEU: {max_bleu:.4f}', 
                    xy=(max_epoch, max_bleu), 
                    xytext=(max_epoch, max_bleu + 0.01),
                    arrowprops=dict(arrowstyle='->', color='red'),
                    ha='center')
    
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f" Training summary saved: {path}")

def save_training_log(train_losses, valid_bleus, config, save_path):
    """Save training log with metrics and configuration"""
    import json
    from datetime import datetime
    
    log_data = {
        'timestamp': datetime.now().isoformat(),
        'config': config,
        'training_metrics': {
            'final_epoch': len(train_losses),
            'final_loss': train_losses[-1] if train_losses else None,
            'min_loss': min(train_losses) if train_losses else None,
            'final_bleu': valid_bleus[-1] if valid_bleus else None,
            'max_bleu': max(valid_bleus) if valid_bleus else None
        },
        'loss_curve': train_losses,
        'bleu_curve': valid_bleus
    }
    
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, indent=2, ensure_ascii=False)
    
    print(f" Training log saved: {save_path}")

# 测试函数
def test_visualization():
    """Test the visualization functions with sample data"""
    print(" Testing visualization functions...")
    
    # 生成测试数据
    test_losses = [8.5, 6.2, 4.8, 3.9, 3.2, 2.8, 2.5, 2.3, 2.1, 1.9]
    test_bleus = [0.01, 0.05, 0.12, 0.18, 0.25, 0.31, 0.36, 0.40, 0.43, 0.45]
    
    test_config = {
        'model_type': 'GRU_dot',
        'learning_rate': 0.001,
        'batch_size': 64,
        'hidden_size': 512
    }
    
    # 测试保存路径
    test_dir = "test_visualization"
    import os
    os.makedirs(test_dir, exist_ok=True)
    
    try:
        # 测试损失曲线
        plot_loss(test_losses, os.path.join(test_dir, "test_loss.png"))
        
        # 测试BLEU曲线
        plot_bleu(test_bleus, os.path.join(test_dir, "test_bleu.png"))
        
        # 测试训练总结
        plot_training_summary(test_losses, test_bleus, os.path.join(test_dir, "test_summary.png"))
        
        # 测试训练日志
        save_training_log(test_losses, test_bleus, test_config, os.path.join(test_dir, "test_log.json"))
        
        print(" All visualization tests passed!")
        
        # 检查生成的文件
        files = os.listdir(test_dir)
        print(f" Generated files: {files}")
        
        return True
        
    except Exception as e:
        print(f" Visualization test failed: {e}")
        return False

if __name__ == "__main__":
    # 运行测试
    test_visualization()