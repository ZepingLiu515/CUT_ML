import re
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

log_path = 'checkpoints/summer2winter_CUT/loss_log.txt'
start_epoch = 25  # 从第 25 轮开始画，跳过前期误差大的阶段
smooth_window = 5  # 滑动平均窗口（单位：epoch）

def smooth(values, window):
    if len(values) < window:
        return values, list(range(len(values)))
    kernel = np.ones(window) / window
    smoothed = np.convolve(values, kernel, mode='valid')
    indices = list(range(window - 1, len(values)))
    return smoothed, indices

# 按 epoch 聚合取平均
epoch_losses = defaultdict(lambda: defaultdict(list))

with open(log_path, 'r') as f:
    for line in f:
        line = line.strip()
        if not line.startswith('(epoch:'):
            continue
        epoch = int(re.search(r'epoch:\s*(\d+)', line).group(1))
        if epoch < start_epoch:
            continue
        for key, val in re.findall(r'(\w+):\s*([\d.]+)', line):
            if key not in ('epoch', 'iters', 'time', 'data'):
                epoch_losses[epoch][key].append(float(val))

# 对每个 epoch 取平均
sorted_epochs = sorted(epoch_losses.keys())
loss_names = sorted({k for d in epoch_losses.values() for k in d})
avg_losses = {name: [] for name in loss_names}
for ep in sorted_epochs:
    for name in loss_names:
        vals = epoch_losses[ep].get(name, [])
        avg_losses[name].append(np.mean(vals) if vals else 0)

# 画图
fig, axes = plt.subplots(len(loss_names), 1, figsize=(12, 3 * len(loss_names)), sharex=True)
if len(loss_names) == 1:
    axes = [axes]

for ax, name in zip(axes, loss_names):
    values = avg_losses[name]
    ax.plot(sorted_epochs, values, linewidth=0.8, alpha=0.4, label='per-epoch avg')
    smoothed, idx = smooth(values, smooth_window)
    ax.plot([sorted_epochs[i] for i in idx], smoothed, linewidth=2, color='red', label='smoothed (window=%d)' % smooth_window)
    ax.set_ylabel(name)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=8)

axes[-1].set_xlabel('Epoch')
fig.suptitle('Training Loss (per-epoch average, from epoch %d)' % start_epoch, fontsize=14)
plt.tight_layout()
plt.savefig('checkpoints/summer2winter_CUT/loss_curve.png', dpi=150)
print('Saved to checkpoints/summer2winter_CUT/loss_curve.png')
plt.show()
