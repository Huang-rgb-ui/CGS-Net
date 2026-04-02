import torch
import os


try:
    from .cgs_net import CGS_Net
except ImportError as e:
    print(f"⚠️ [Warning] Model import failed: {e}")


def model_generator(method, pretrained_model_path=None, **kwargs):

    method = method.lower().strip()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = None

    if method == 'cgs_net':
        default_args = {'in_chn': 3, 'out_chn': 270, 'targets': [30, 135, 270], 'base_dim': 32, 'num_blocks': [2, 2, 2]}
        default_args.update(kwargs)
        print(f"🔥 Creating CGS_Net (Context-Guided Spectral Net) with args: {default_args}")
        model = CGS_Net(**default_args).to(device)

    if pretrained_model_path is not None and os.path.exists(pretrained_model_path):
        print(f'🔄 Loading pretrained model from: {pretrained_model_path}')
        try:
            checkpoint = torch.load(pretrained_model_path, map_location='cpu')
            state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
            new_state_dict = {k.replace('module.', '') if 'module.' in k else k: v for k, v in state_dict.items()}
            model.load_state_dict(new_state_dict, strict=True)
            print('✅ Model weights loaded successfully!')
        except Exception as e:
            print(f'❌ Failed to load checkpoint: {e}')
            print('⚠️ Using randomly initialized weights.')
    else:
        print(f'🎲 Using randomly initialized weights for {method}.')

    return model