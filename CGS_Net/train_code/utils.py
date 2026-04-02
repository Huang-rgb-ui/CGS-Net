import torch
import torch.nn as nn
import math
import logging



class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def time2file_name(time_str):
    return time_str.replace(' ', '_').replace(':', '_').replace('-', '_').split('.')[0]

def initialize_logger(file_dir):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(message)s', "%Y-%m-%d %H:%M:%S")
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    file_handler = logging.FileHandler(file_dir, mode='a')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


class Masked_SAM_Loss(nn.Module):

    def __init__(self):
        super().__init__()
    def forward(self, pred, target, mask):
        eps = 1e-8
        dot_product = torch.sum(pred * target, dim=1, keepdim=True)
        norm_pred = torch.norm(pred, dim=1, keepdim=True)
        norm_target = torch.norm(target, dim=1, keepdim=True)
        cos_sim = dot_product / (norm_pred * norm_target + eps)
        cos_sim = torch.clamp(cos_sim, -1.0 + eps, 1.0 - eps)
        sam_map = torch.acos(cos_sim) * mask
        valid_elements = mask.sum() + eps
        return sam_map.sum() / valid_elements

class Masked_L1Loss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, pred, target, mask):
        diff = torch.abs(pred - target) * mask
        # 防止除以 0
        valid_elements = mask.sum() * pred.shape[1] + 1e-8
        return diff.sum() / valid_elements

class Masked_Progressive_Loss(nn.Module):

    def __init__(self, targets=[30, 135, 270]):
        super().__init__()
        self.targets = targets

    def forward(self, preds, target_full, mask):
        total_loss = 0

        for i, pred in enumerate(preds):
            current_bands = self.targets[i]

            # 动态光谱降采样
            if current_bands < target_full.shape[1]:
                indices = torch.linspace(0, target_full.shape[1] - 1, current_bands).long().to(target_full.device)
                current_target = target_full[:, indices, :, :]
            else:
                current_target = target_full

            # 计算纯净的 L1 Loss
            diff = torch.abs(pred - current_target) * mask
            valid_elements = mask.sum() * pred.shape[1] + 1e-8
            total_loss += diff.sum() / valid_elements

        return total_loss

def calculate_masked_psnr_rmse(pred, target, mask):
    with torch.no_grad():
        diff = (pred - target) * mask
        mse = (diff ** 2).sum() / (mask.sum() * pred.shape[1] + 1e-8)
        rmse = torch.sqrt(mse)
        if mse == 0:
            psnr = 100.0
        else:
            psnr = 10 * math.log10(1.0 / mse.item())
    return rmse.item(), psnr

class Loss_RMSE(nn.Module):
    def __init__(self):
        super(Loss_RMSE, self).__init__()

    def forward(self, pred, target, mask):
        # 确保计算的对称性，防止 pred 和 target 传参顺序颠倒
        diff = (pred - target) * mask
        mse = torch.sum(diff ** 2) / (torch.sum(mask) * pred.shape[1] + 1e-8)
        rmse = torch.sqrt(mse)
        return rmse

class Loss_PSNR_Global(nn.Module):
    def __init__(self):
        super(Loss_PSNR_Global, self).__init__()

    def forward(self, pred, target, mask):
        diff = (pred - target) * mask
        mse = torch.sum(diff ** 2) / (torch.sum(mask) * pred.shape[1] + 1e-8)
        if mse == 0:
            return torch.tensor(100.0).to(pred.device)
        psnr = 10 * torch.log10(1.0 / mse)
        return psnr