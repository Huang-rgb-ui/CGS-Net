import torch
import argparse
import torch.optim as optim
import os
import datetime
import gc
import sys


from architecture import model_generator
from dataset_longkou import LongKouMemoryDataset
from utils import AverageMeter, initialize_logger, time2file_name, Masked_L1Loss, Masked_Progressive_Loss, \
    calculate_masked_psnr_rmse
from torch.utils.data import DataLoader

# ================= 命令行参数配置 =================
parser = argparse.ArgumentParser(description="WHU-Hi Agriculture Spectral Recovery")

parser.add_argument('--method', type=str, default='cgs_net', help='模型名称')
parser.add_argument('--resume', action='store_true', default=True, help='是否开启断点续训')
parser.add_argument('--pretrained_model_path', type=str, default=None, help='预训练权重路径')

parser.add_argument("--batch_size", type=int, default=4, help="batch size")
parser.add_argument("--patch_size", type=int, default=128, help="patch size")
parser.add_argument("--end_epoch", type=int, default=5000, help="总训练大周期数")
parser.add_argument("--init_lr", type=float, default=2e-4, help="initial learning rate")
parser.add_argument("--val_freq", type=int, default=500, help="多少个iteration验证一次")

parser.add_argument("--data_dir", type=str, default='../dataset', help='存放 LongKou .mat 的文件夹')
parser.add_argument("--exp_root", type=str, default='./exp', help='实验结果保存根目录')
parser.add_argument("--gpu_id", type=str, default='0', help='GPU ID')

opt = parser.parse_args()

os.environ["CUDA_DEVICE_ORDER"] = 'PCI_BUS_ID'
os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu_id


def clean_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_experiment_dirs(method_name, exp_root):
    method_root = os.path.join(exp_root, method_name)
    os.makedirs(method_root, exist_ok=True)
    resume_dir = os.path.join(method_root, 'resume')
    os.makedirs(resume_dir, exist_ok=True)
    date_time = time2file_name(str(datetime.datetime.now()))
    current_run_dir = os.path.join(method_root, date_time)
    os.makedirs(current_run_dir, exist_ok=True)
    return current_run_dir, resume_dir


def main():
    clean_memory()
    print(f"\n=== 🌱 开始训练 WHU-Hi-LongKou: {opt.method} (270 Bands) ===")

    current_run_dir, resume_dir = get_experiment_dirs(opt.method, opt.exp_root)
    resume_file_path = os.path.join(resume_dir, 'latest_checkpoint.pth')

    logger = initialize_logger(os.path.join(current_run_dir, 'train.log'))
    logger.info(f"Arguments: {opt}")

    print(f"⏳ 正在初始化内存数据集, 路径: {opt.data_dir}")
    train_data = LongKouMemoryDataset(opt.data_dir, split='train', patch_size=opt.patch_size, stride=32,
                                      train_ratio=0.7)

    val_data = LongKouMemoryDataset(opt.data_dir, split='val', patch_size=opt.patch_size, stride=16, train_ratio=0.7)

    train_loader = DataLoader(dataset=train_data, batch_size=opt.batch_size, shuffle=True, num_workers=0,
                              drop_last=True)
    val_loader = DataLoader(dataset=val_data, batch_size=4, shuffle=False, num_workers=0)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔨 正在构建模型 {opt.method} ...")
    model = model_generator(opt.method, opt.pretrained_model_path)
    model.to(device)

    criterion_progressive = Masked_Progressive_Loss(targets=[30, 135, 270]).to(device)
    criterion_single = Masked_L1Loss().to(device)

    optimizer = optim.Adam(model.parameters(), lr=opt.init_lr, betas=(0.9, 0.999), weight_decay=1e-4)

    start_iteration = 0
    best_psnr = 0.0
    total_iteration = len(train_loader) * opt.end_epoch

    if opt.resume and os.path.isfile(resume_file_path):
        checkpoint = torch.load(resume_file_path, map_location=device)
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_iteration = checkpoint['iter']
        best_psnr = checkpoint.get('best_psnr', 0.0)
        print(f"✅ 恢复成功: Iter {start_iteration}, Best PSNR {best_psnr:.4f}")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_iteration, eta_min=1e-6)
    if opt.resume and start_iteration > 0:
        scheduler.last_epoch = start_iteration

    iteration = start_iteration
    print(f"🚀 开始迭代 (Start: {iteration} -> End: {total_iteration})...")

    try:
        while iteration < total_iteration:
            model.train()
            losses = AverageMeter()

            for batch_idx, (rgb, hsi_gt, raw_mask) in enumerate(train_loader):
                rgb, hsi_gt, raw_mask = rgb.to(device), hsi_gt.to(device), raw_mask.to(device)

                valid_mask = ((raw_mask >= 1) & (raw_mask <= 6)).float()

                outputs = model(rgb)

                if isinstance(outputs, (list, tuple)):

                    loss = criterion_progressive(outputs, hsi_gt, valid_mask)
                else:
                    loss = criterion_single(outputs, hsi_gt, valid_mask)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

                losses.update(loss.item())
                iteration += 1

                if iteration % 50 == 0:
                    print(
                        f'[Iter:{iteration}/{total_iteration}] LR:{optimizer.param_groups[0]["lr"]:.8f} Masked-Loss:{losses.avg:.6f}')

                if iteration % opt.val_freq == 0:
                    print(f"\n--- 验证中 (Iter {iteration}) ---")
                    rmse, psnr = validate(val_loader, model, device)

                    print(f"🌾 Result -> Masked PSNR: {psnr:.4f} dB | Masked RMSE: {rmse:.6f}")
                    logger.info(f"Iter:{iteration}, PSNR:{psnr:.4f}, RMSE:{rmse:.6f}")

                    if psnr > best_psnr:
                        best_psnr = psnr
                        print(f"🔥 新纪录! 保存模型到: {current_run_dir}")
                        torch.save(model.state_dict(), os.path.join(current_run_dir, 'best_model.pth'))
                        torch.save({
                            'iter': iteration, 'state_dict': model.state_dict(),
                            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                            'best_psnr': best_psnr
                        }, resume_file_path)

                    clean_memory()
                    model.train()

                    if iteration >= total_iteration: break

    except KeyboardInterrupt:
        print("\n🛑 用户中断训练，保存断点...")
        torch.save({
            'iter': iteration, 'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'best_psnr': best_psnr
        }, resume_file_path)
        sys.exit(0)


def validate(val_loader, model, device):
    was_training = model.training
    model.eval()

    losses_rmse = AverageMeter()
    losses_psnr = AverageMeter()

    with torch.no_grad():
        for rgb, hsi_gt, raw_mask in val_loader:
            rgb, hsi_gt, raw_mask = rgb.to(device), hsi_gt.to(device), raw_mask.to(device)

            valid_mask = ((raw_mask >= 1) & (raw_mask <= 6)).float()

            output = model(rgb)
            if isinstance(output, (list, tuple)):
                output = output[-1]

            rmse, psnr = calculate_masked_psnr_rmse(output, hsi_gt, valid_mask)

            losses_rmse.update(rmse)
            losses_psnr.update(psnr)

    if was_training:
        model.train()

    return losses_rmse.avg, losses_psnr.avg


if __name__ == '__main__':
    main()