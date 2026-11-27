"""
绘制 FID 曲线图
"""

import re
import matplotlib.pyplot as plt

# 读取 FID 结果
fid_file = './checkpoints/summer2winter_CUT/fid_results/fid_scores.txt'

epochs = []
fids = []

with open(fid_file, 'r', encoding='utf-8') as f:
    for line in f:
        match = re.match(r'epoch(\d+):\s+([\d.]+)', line)
        if match:
            epochs.append(int(match.group(1)))
            fids.append(float(match.group(2)))

# 按 epoch 排序
data = sorted(zip(epochs, fids))
epochs, fids = zip(*data)

# 找到最佳 epoch
best_idx = fids.index(min(fids))
best_epoch = epochs[best_idx]
best_fid = fids[best_idx]

# 画图
plt.figure(figsize=(12, 6))
plt.plot(epochs, fids, 'b-o', linewidth=2, markersize=6, label='FID Score')
plt.plot(best_epoch, best_fid, 'r*', markersize=20, label=f'Best: epoch {best_epoch} (FID={best_fid:.2f})')

plt.xlabel('Epoch', fontsize=14)
plt.ylabel('FID Score (Lower is Better)', fontsize=14)
plt.title('FID Score vs Training Epoch', fontsize=16)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)

# 标注最佳点
plt.annotate(f'epoch {best_epoch}\nFID = {best_fid:.2f}',
             xy=(best_epoch, best_fid),
             xytext=(best_epoch + 20, best_fid + 10),
             fontsize=11,
             arrowprops=dict(arrowstyle='->', color='red'))

plt.tight_layout()
plt.savefig('./checkpoints/summer2winter_CUT/fid_results/fid_curve.png', dpi=150)
print(f"Saved to: ./checkpoints/summer2winter_CUT/fid_results/fid_curve.png")
print(f"\nBest epoch: {best_epoch}")
print(f"Best FID: {best_fid:.2f}")
plt.show()
