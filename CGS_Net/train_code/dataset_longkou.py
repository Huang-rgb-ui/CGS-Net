import os
import torch
import numpy as np
import scipy.io as sio
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt


class LongKouMemoryDataset(Dataset):
    def __init__(self, data_dir, split='train', patch_size=128, stride=64, train_ratio=0.8):
        super().__init__()
        self.split = split
        self.patch_size = patch_size

        mat_path = os.path.join(data_dir, "WHU_Hi_LongKou.mat")
        gt_path = os.path.join(data_dir, "WHU_Hi_LongKou_gt.mat")

        print(f"[{split.upper()}] ⏳ 正在将大矩阵载入内存...")

        data_cube = sio.loadmat(mat_path)['WHU_Hi_LongKou'].astype(np.float32)
        gt_cube = sio.loadmat(gt_path)['WHU_Hi_LongKou_gt']

        max_val = np.max(data_cube)
        data_cube = data_cube / max_val


        r_idx, g_idx, b_idx = 114, 68, 23
        rgb_cube = data_cube[:, :, [r_idx, g_idx, b_idx]]
        rgb_normalized = np.zeros_like(rgb_cube, dtype=np.float32)

        for i in range(3):
            channel = rgb_cube[:, :, i]
            p2, p98 = np.percentile(channel, 2), np.percentile(channel, 98)
            channel_clipped = np.clip(channel, p2, p98)
            rgb_normalized[:, :, i] = (channel_clipped - p2) / (p98 - p2 + 1e-8)


        H, W, C = data_cube.shape
        split_h = int(H * train_ratio)

        if split == 'train':
            self.data = data_cube[:split_h, :, :]
            self.rgb = rgb_normalized[:split_h, :, :]
            self.gt = gt_cube[:split_h, :]
        elif split == 'val':
            self.data = data_cube[split_h:, :, :]
            self.rgb = rgb_normalized[split_h:, :, :]
            self.gt = gt_cube[split_h:, :]
        else:
            raise ValueError("split 必须是 'train' 或 'val'")

        self.coords = []
        cur_H, cur_W = self.data.shape[:2]

        # 标准滑窗
        for y in range(0, cur_H - patch_size + 1, stride):
            for x in range(0, cur_W - patch_size + 1, stride):
                # 提取当前 Patch 的 GT
                patch_gt = self.gt[y: y + patch_size, x: x + patch_size]

                if np.any((patch_gt >= 1) & (patch_gt <= 6)):
                    self.coords.append((y, x))

        print(f"[{split.upper()}] ✅ 载入完成! 占用极小内存。共提取合法 Patch 数量: {len(self.coords)}")

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, idx):
        y, x = self.coords[idx]

        hsi_patch = self.data[y: y + self.patch_size, x: x + self.patch_size, :]
        rgb_patch = self.rgb[y: y + self.patch_size, x: x + self.patch_size, :]
        gt_patch = self.gt[y: y + self.patch_size, x: x + self.patch_size]


        mask_patch = ((gt_patch >= 1) & (gt_patch <= 6)).astype(np.float32)

        mask_patch = np.expand_dims(mask_patch, axis=0)


        hsi_tensor = torch.from_numpy(hsi_patch.transpose(2, 0, 1).copy())
        rgb_tensor = torch.from_numpy(rgb_patch.transpose(2, 0, 1).copy())
        mask_tensor = torch.from_numpy(mask_patch.copy())

        return rgb_tensor, hsi_tensor, mask_tensor



if __name__ == "__main__":

    data_dir = '../dataset'

    train_dataset = LongKouMemoryDataset(data_dir, split='train', patch_size=128, stride=32)

    val_dataset = LongKouMemoryDataset(data_dir, split='val', patch_size=128, stride=64)

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0)

    for rgb, hsi, mask in train_loader:
        print("\n📦 Batch 测试成功:")
        print(f"RGB Input shape: {rgb.shape}")
        print(f"HSI Target shape: {hsi.shape}")
        print(f"Mask shape: {mask.shape}")

        plt.figure(figsize=(8, 4))
        plt.subplot(1, 2, 1)
        plt.imshow(rgb[0].permute(1, 2, 0).numpy())
        plt.title("RGB Input Patch")
        plt.axis('off')

        plt.subplot(1, 2, 2)
        plt.imshow(mask[0, 0].numpy(), cmap='gray')
        plt.title("LongKou Crop Mask (1-6)")
        plt.axis('off')

        plt.show()
        break