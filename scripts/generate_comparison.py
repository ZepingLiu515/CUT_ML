"""
生成不同 epoch 的对比图
第一行：原图（重复5次）
第二行：不同 epoch 生成的结果

使用方法:
    python scripts/generate_comparison.py
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
import io
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from options.test_options import TestOptions
from data import create_dataset
from models import create_model
import util.util as util


def load_model(epoch, device='cuda'):
    """加载指定 epoch 的模型"""
    sys.argv = ['test.py',
                '--dataroot', './datasets/summer2winter_yosemite',
                '--name', 'summer2winter_CUT',
                '--checkpoints_dir', './checkpoints',
                '--model', 'cut',
                '--direction', 'AtoB',
                '--dataset_mode', 'single',
                '--num_test', '1',
                '--gpu_ids', '-1',  # CPU mode
                '--serial_batches',
                '--no_flip',
                '--eval']

    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    try:
        opt = TestOptions().parse()
    finally:
        sys.stdout = old_stdout

    # 手动设置输入图片路径
    opt.dataroot = './datasets/summer2winter_yosemite/trainA/2011-06-16 10_36_17.jpg'

    # 创建模型
    opt.isTrain = False
    model = create_model(opt)

    # 加载权重
    epoch_dir = os.path.join('./checkpoints/summer2winter_CUT/web/images', f'epoch{epoch:03d}')
    weight_file = os.path.join(epoch_dir, f'{epoch}_net_G.pth')

    if not os.path.exists(weight_file):
        print(f"Weight not found: {weight_file}")
        return None

    state_dict = torch.load(weight_file, map_location=str(model.device))
    if hasattr(state_dict, '_metadata'):
        del state_dict._metadata
    model.netG.load_state_dict(state_dict)
    model.eval()

    return model


def generate_image(model, image_path):
    """用模型生成单张图片"""
    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(256),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0)

    # CUT 模型需要 A 和 B，这里用同一个图片作为 B
    data = {
        'A': img_tensor,
        'B': img_tensor,
        'A_paths': [image_path],
        'B_paths': [image_path]
    }

    # 生成
    with torch.no_grad():
        model.set_input(data)
        model.test()
        visuals = model.get_current_visuals()
        fake_B = util.tensor2im(visuals['fake_B'])

    return fake_B


def create_comparison_grid(image_path, epochs, output_path):
    """创建 2×5 对比图"""
    # 加载原图
    original = Image.open(image_path).convert('RGB')
    original = original.resize((256, 256), Image.LANCZOS)
    original_np = np.array(original)

    # 生成不同 epoch 的结果
    results = []
    for epoch in epochs:
        print(f"Generating epoch {epoch}...")
        model = load_model(epoch)
        if model is None:
            print(f"Skipping epoch {epoch}")
            continue
        fake_B = generate_image(model, image_path)
        results.append((epoch, fake_B))

    if len(results) == 0:
        print("No valid epochs found!")
        return

    # 创建 2×5 网格
    n_cols = len(results)
    grid_width = 256 * n_cols
    grid_height = 256 * 2

    grid = Image.new('RGB', (grid_width, grid_height))

    # 第一行：原图（重复）
    for i in range(n_cols):
        grid.paste(original, (i * 256, 0))

    # 第二行：生成结果
    for i, (epoch, fake_B) in enumerate(results):
        fake_img = Image.fromarray(fake_B)
        fake_img = fake_img.resize((256, 256), Image.LANCZOS)
        grid.paste(fake_img, (i * 256, 256))

    # 保存
    grid.save(output_path)
    print(f"Saved: {output_path}")


if __name__ == '__main__':
    image_path = './datasets/summer2winter_yosemite/trainA/2011-06-16 10_36_17.jpg'
    epochs = [1, 50, 140, 270, 400]
    output_path = './docs/epoch_comparison.png'

    print(f"Input image: {image_path}")
    print(f"Epochs: {epochs}")
    print(f"Output: {output_path}")
    print()

    create_comparison_grid(image_path, epochs, output_path)
