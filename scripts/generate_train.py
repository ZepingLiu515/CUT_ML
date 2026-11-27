"""
用指定 epoch 的模型转换 trainA 图片，生成 4x4 对比图

使用方法:
    python generate_train.py --epoch 270 --num 50
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
import io
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from options.test_options import TestOptions
from data import create_dataset
from models import create_model
import util.util as util


def main():
    epoch = 270
    num_images = 100
    output_dir = f'./checkpoints/summer2winter_CUT/fid_results/generated_images/epoch{epoch:03d}/trainA_grids'

    # 创建 opt（静默模式）
    sys.argv = ['test.py',
                '--dataroot', './datasets/summer2winter_yosemite',
                '--name', 'summer2winter_CUT',
                '--checkpoints_dir', './checkpoints',
                '--model', 'cut',
                '--direction', 'AtoB',
                '--dataset_mode', 'unaligned',
                '--phase', 'train',  # 使用 trainA
                '--num_test', str(num_images),
                '--gpu_ids', '-1',  # CPU 模式
                '--serial_batches',
                '--no_flip',
                '--eval']

    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    try:
        opt = TestOptions().parse()
    finally:
        sys.stdout = old_stdout

    # 加载模型
    epoch_dir = os.path.join(opt.checkpoints_dir, opt.name, 'web', 'images', f'epoch{epoch:03d}')
    weight_file = os.path.join(epoch_dir, f'{epoch}_net_G.pth')

    dataset = create_dataset(opt)

    opt.isTrain = False
    model = create_model(opt)
    model.data_dependent_initialize(next(iter(dataset)))

    state_dict = torch.load(weight_file, map_location=str(model.device))
    if hasattr(state_dict, '_metadata'):
        del state_dict._metadata
    model.netG.load_state_dict(state_dict)
    model.eval()

    os.makedirs(output_dir, exist_ok=True)

    # 生成图片
    real_A_list = []
    fake_B_list = []

    print(f"Generating {num_images} images from trainA with epoch {epoch}...")

    for i, data in enumerate(dataset):
        if i >= num_images:
            break
        model.set_input(data)
        model.test()
        visuals = model.get_current_visuals()

        real_A_list.append(util.tensor2im(visuals['real_A']))
        fake_B_list.append(util.tensor2im(visuals['fake_B']))
        print(f"  [{i+1}/{num_images}]")

    # 拼成 4x4 对比图（每 8 对一张）
    pairs_per_grid = 8
    grid_count = 0

    for start in range(0, len(real_A_list), pairs_per_grid):
        end = start + pairs_per_grid
        if end > len(real_A_list):
            break

        real_batch = real_A_list[start:end]
        fake_batch = fake_B_list[start:end]

        # 4x4: row0=real, row1=fake, row2=real, row3=fake
        row1 = np.concatenate(real_batch[0:4], axis=1)
        row2 = np.concatenate(fake_batch[0:4], axis=1)
        row3 = np.concatenate(real_batch[4:8], axis=1)
        row4 = np.concatenate(fake_batch[4:8], axis=1)

        grid = np.concatenate([row1, row2, row3, row4], axis=0)
        save_path = os.path.join(output_dir, f'grid_{grid_count:03d}.png')
        util.save_image(grid, save_path)
        grid_count += 1
        print(f"  Saved: {save_path}")

    print(f"\nDone! Generated {grid_count} grid images in: {output_dir}")


if __name__ == '__main__':
    main()
