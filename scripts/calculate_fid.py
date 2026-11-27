"""
FID (Fréchet Inception Distance) Calculator for CUT
加载模型权重，用 testA 生成 fake_B，和 testB 计算 FID

FID 越低表示生成质量越好

使用方法:
    python calculate_fid.py
    python calculate_fid.py --epochs 100 200 300
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'  # 解决 OpenMP 重复初始化问题

import re
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import inception_v3
from PIL import Image
from scipy import linalg
from tqdm import tqdm
from collections import OrderedDict

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from options.test_options import TestOptions
from data import create_dataset
from models import create_model
import util.util as util


# ==================== FID 计算核心 ====================

class ImageFolder(Dataset):
    """加载图像目录"""
    def __init__(self, root_dir, transform=None, max_images=None):
        self.transform = transform
        self.image_paths = []
        valid_ext = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

        for f in sorted(os.listdir(root_dir)):
            ext = os.path.splitext(f)[1].lower()
            if ext in valid_ext:
                self.image_paths.append(os.path.join(root_dir, f))

        if max_images and len(self.image_paths) > max_images:
            self.image_paths = self.image_paths[:max_images]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img


def get_inception(device):
    """加载 InceptionV3"""
    model = inception_v3(pretrained=True)
    model.fc = nn.Identity()
    model.to(device)
    model.eval()
    return model


def extract_features(loader, model, device):
    """提取特征"""
    feats = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="    Extracting"):
            batch = batch.to(device)
            feat = model(batch)
            feats.append(feat.cpu().numpy())
    return np.concatenate(feats, axis=0)


def calc_fid(mu1, sig1, mu2, sig2):
    """计算 FID"""
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sig1 @ sig2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(sig1 + sig2 - 2 * covmean))


def compute_fid(real_dir, fake_dir, device='cuda', batch_size=32):
    """计算两个目录之间的 FID"""
    transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    real_ds = ImageFolder(real_dir, transform)
    fake_ds = ImageFolder(fake_dir, transform)

    real_loader = DataLoader(real_ds, batch_size=batch_size, shuffle=False)
    fake_loader = DataLoader(fake_ds, batch_size=batch_size, shuffle=False)

    model = get_inception(device)

    real_feats = extract_features(real_loader, model, device)
    fake_feats = extract_features(fake_loader, model, device)

    mu_r = np.mean(real_feats, axis=0)
    sig_r = np.cov(real_feats, rowvar=False)
    mu_f = np.mean(fake_feats, axis=0)
    sig_f = np.cov(fake_feats, rowvar=False)

    return calc_fid(mu_r, sig_r, mu_f, sig_f)


# ==================== 用模型生成 fake_B ====================

def generate_fake_B(opt, epoch, output_dir):
    """
    加载指定 epoch 的生成器，用 testA 生成 fake_B

    Args:
        opt: 测试选项
        epoch: epoch 编号
        output_dir: 生成图像保存目录

    Returns:
        生成的图像数量
    """
    # 设置 epoch 和权重目录
    opt.epoch = str(epoch)
    opt.num_threads = 0
    opt.batch_size = 1
    opt.serial_batches = True
    opt.no_flip = True
    opt.display_id = -1
    opt.eval = True

    # 设置权重加载目录为 epoch 目录
    epoch_dir = os.path.join(opt.checkpoints_dir, opt.name, 'web', 'images', f'epoch{epoch:03d}')
    if not os.path.exists(epoch_dir):
        print(f"  Epoch dir not found: {epoch_dir}")
        return 0

    # 检查权重文件是否存在（命名格式: X_net_G.pth）
    weight_file = os.path.join(epoch_dir, f'{epoch}_net_G.pth')
    if not os.path.exists(weight_file):
        # 尝试带前导零的格式
        weight_file = os.path.join(epoch_dir, f'{epoch:03d}_net_G.pth')
        if not os.path.exists(weight_file):
            print(f"  Weight not found: {epoch_dir}/{epoch}_net_G.pth")
            return 0

    try:
        # 创建数据集（testA）- 静默模式
        import io
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            dataset = create_dataset(opt)
            opt.isTrain = False
            model = create_model(opt)
            model.data_dependent_initialize(next(iter(dataset)))
        finally:
            sys.stdout = old_stdout

        # 手动加载权重
        state_dict = torch.load(weight_file, map_location=str(model.device))
        if hasattr(state_dict, '_metadata'):
            del state_dict._metadata
        model.netG.load_state_dict(state_dict)
        model.eval()

        os.makedirs(output_dir, exist_ok=True)
        fake_dir = os.path.join(output_dir, 'fake_B')
        grids_dir = os.path.join(output_dir, 'grids')
        os.makedirs(fake_dir, exist_ok=True)
        os.makedirs(grids_dir, exist_ok=True)

        # 收集 real_A 和 fake_B
        real_A_list = []
        fake_B_list = []

        for i, data in enumerate(dataset):
            if i >= opt.num_test:
                break
            model.set_input(data)
            model.test()
            visuals = model.get_current_visuals()

            real_A = util.tensor2im(visuals['real_A'])
            fake_B = util.tensor2im(visuals['fake_B'])

            real_A_list.append(real_A)
            fake_B_list.append(fake_B)

            # 单独保存 fake_B（用于 FID 计算）
            util.save_image(fake_B, os.path.join(fake_dir, f'{i:04d}.png'))

        # 每 8 对拼成一张 4x4 对比图
        # 第1、3行: real_A  第2、4行: fake_B
        pairs_per_grid = 8
        grid_count = 0

        for start in range(0, len(real_A_list), pairs_per_grid):
            end = start + pairs_per_grid
            if end > len(real_A_list):
                break

            real_batch = real_A_list[start:end]
            fake_batch = fake_B_list[start:end]

            # 拼成 4x4: row0=real, row1=fake, row2=real, row3=fake
            row1 = np.concatenate(real_batch[0:4], axis=1)   # real 1-4
            row2 = np.concatenate(fake_batch[0:4], axis=1)   # fake 1-4
            row3 = np.concatenate(real_batch[4:8], axis=1)   # real 5-8
            row4 = np.concatenate(fake_batch[4:8], axis=1)   # fake 5-8

            grid = np.concatenate([row1, row2, row3, row4], axis=0)

            util.save_image(grid, os.path.join(grids_dir, f'grid_{grid_count:03d}.png'))
            grid_count += 1

        return len(real_A_list)

    except Exception as e:
        print(f"  Error: {e}")
        return 0


# ==================== 主程序 ====================

def get_available_epochs(base_dir):
    """扫描可用的 epoch"""
    epochs = []
    for d in os.listdir(base_dir):
        m = re.match(r'epoch(\d+)', d)
        if m:
            epochs.append(int(m.group(1)))
    return sorted(epochs)


def print_results(results):
    """打印结果"""
    print("\n" + "=" * 60)
    print("  FID Results (Lower is Better)")
    print("=" * 60)

    sorted_results = sorted(results.items(), key=lambda x: x[1])

    for rank, (name, fid) in enumerate(sorted_results, 1):
        marker = " ← Best" if rank == 1 else ""
        print(f"  {rank:2d}. epoch{name}: {fid:.2f}{marker}")

    print("=" * 60)

    if len(sorted_results) > 1:
        best_name, best_fid = sorted_results[0]
        worst_name, worst_fid = sorted_results[-1]
        improvement = ((worst_fid - best_fid) / worst_fid) * 100
        print(f"\n  Best epoch: {best_name}")
        print(f"  FID: {best_fid:.2f}")
        print(f"  Improvement over worst: {improvement:.1f}%")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='FID Calculator for CUT')
    parser.add_argument('--dataroot', type=str, default='./datasets/summer2winter_yosemite')
    parser.add_argument('--name', type=str, default='summer2winter_CUT')
    parser.add_argument('--checkpoints_dir', type=str, default='./checkpoints')
    parser.add_argument('--epochs', nargs='+', type=int, default=None,
                       help='Specific epochs (default: all)')
    parser.add_argument('--num_test', type=int, default=50,
                       help='Number of test images per epoch (use 50 for speed, 238 for full)')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--save_dir', type=str, default=None,
                       help='Directory to save generated images (default: checkpoints/<name>/fid_results)')

    args = parser.parse_args()

    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'

    # 扫描可用 epoch
    base_dir = os.path.join(args.checkpoints_dir, args.name, 'web', 'images')
    if args.epochs:
        epochs = args.epochs
    else:
        epochs = get_available_epochs(base_dir)

    print(f"\n{'='*60}")
    print(f"  FID Evaluation: {args.name}")
    print(f"  Epochs to evaluate: {len(epochs)}")
    print(f"  Test images per epoch: {args.num_test}")
    print(f"  Device: {args.device}")
    print(f"{'='*60}\n")

    # 真实图像目录（testB = 真实冬天）
    real_dir = os.path.join(args.dataroot, 'testB')

    # 生成图像保存目录
    if args.save_dir:
        gen_base = args.save_dir
    else:
        gen_base = os.path.join(args.checkpoints_dir, args.name, 'fid_results', 'generated_images')

    # Step 1: 生成 fake_B
    print("Step 1: Generating fake_B images from testA...")
    gen_dirs = {}
    total_epochs = len(epochs)

    for idx, epoch in enumerate(epochs, 1):
        print(f"\n[{idx}/{total_epochs}] Processing epoch {epoch}...")
        gen_dir = os.path.join(gen_base, f'epoch{epoch:03d}')

        # 如果已生成过，跳过
        fake_b_dir = os.path.join(gen_dir, 'fake_B')
        if os.path.exists(fake_b_dir) and len(os.listdir(fake_b_dir)) > 0:
            gen_dirs[epoch] = fake_b_dir
            continue

        # 创建临时 opt 对象（静默模式，不打印选项）
        sys.argv = ['test.py',
                    '--dataroot', args.dataroot,
                    '--name', args.name,
                    '--checkpoints_dir', args.checkpoints_dir,
                    '--model', 'cut',
                    '--direction', 'AtoB',
                    '--dataset_mode', 'unaligned',
                    '--num_test', str(args.num_test),
                    '--gpu_ids', '0' if args.device == 'cuda' else '-1']

        # 临时屏蔽输出
        import io
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            opt = TestOptions().parse()
        finally:
            sys.stdout = old_stdout

        count = generate_fake_B(opt, epoch, gen_dir)

        if count > 0:
            gen_dirs[epoch] = os.path.join(gen_dir, 'fake_B')  # FID 用单独的 fake_B
        else:
            print(f"  Skipping epoch {epoch}")

    if not gen_dirs:
        print("\nNo valid epochs found!")
        exit(1)

    print(f"\nGenerated images for {len(gen_dirs)} epochs")

    # Step 2: 计算 FID
    print("\nStep 2: Calculating FID scores...")
    results = {}

    for epoch in tqdm(sorted(gen_dirs.keys()), desc="Computing FID"):
        fake_dir = gen_dirs[epoch]
        fid = compute_fid(real_dir, fake_dir, args.device, args.batch_size)
        results[epoch] = fid
        tqdm.write(f"  epoch{epoch:03d}: FID = {fid:.2f}")

    # Step 3: 打印结果
    print_results(results)

    # 保存 FID 结果
    result_dir = os.path.join(args.checkpoints_dir, args.name, 'fid_results')
    os.makedirs(result_dir, exist_ok=True)

    result_file = os.path.join(result_dir, 'fid_scores.txt')
    with open(result_file, 'w', encoding='utf-8') as f:
        f.write(f"FID Results for {args.name}\n")
        f.write(f"{'='*50}\n")
        f.write(f"Test images per epoch: {args.num_test}\n\n")
        for epoch, fid in sorted(results.items(), key=lambda x: x[1]):
            f.write(f"epoch{epoch:03d}: {fid:.2f}\n")
    print(f"\nFID scores saved to: {result_file}")

    # 保存每轮生成图像的位置
    print(f"\nGenerated images saved in: {gen_base}")
    for epoch in sorted(gen_dirs.keys()):
        print(f"  epoch{epoch:03d}: {gen_dirs[epoch]}")
