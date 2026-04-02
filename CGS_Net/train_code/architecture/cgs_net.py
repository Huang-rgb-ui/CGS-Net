import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange



class ContextGuidedFFN(nn.Module):
    def __init__(self, dim, expansion_factor=2.0):
        super(ContextGuidedFFN, self).__init__()
        hidden_dim = int(dim * expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_dim * 2, kernel_size=1, bias=False)

        self.dwconv_gate = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=5, stride=1, padding=2,
                                     groups=hidden_dim, bias=False)
        self.dwconv_feat = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1,
                                     groups=hidden_dim, bias=False)
        self.project_out = nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=False)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = x.chunk(2, dim=1)

        x1 = self.dwconv_gate(x1)
        x2 = self.dwconv_feat(x2)

        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


class LocalityEnhancedSpectralAttention(nn.Module):
    def __init__(self, dim, num_heads=4, bias=False):
        super(LocalityEnhancedSpectralAttention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)

        self.v_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)

        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=1)

        v = v + self.v_dwconv(v)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        out = self.project_out(out)
        return out


class CGS_Block(nn.Module):
    def __init__(self, dim):
        super(CGS_Block, self).__init__()
        self.norm1 = nn.BatchNorm2d(dim)
        self.attn = LocalityEnhancedSpectralAttention(dim)
        self.norm2 = nn.BatchNorm2d(dim)
        self.ffn = ContextGuidedFFN(dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class CGS_Net(nn.Module):
    def __init__(self, in_chn=3, out_chn=270, targets=[30, 135, 270], base_dim=32, num_blocks=[2, 2, 2]):
        super(CGS_Net, self).__init__()
        self.targets = targets

        self.stem = nn.Conv2d(in_chn, base_dim, 3, 1, 1)

        # Stage 1
        self.stage1 = nn.Sequential(*[CGS_Block(base_dim) for _ in range(num_blocks[0])])
        self.map1 = nn.Conv2d(base_dim, targets[0], 3, 1, 1)

        # Stage 2
        self.up2 = nn.Conv2d(base_dim + targets[0], base_dim * 2, 1)
        self.stage2 = nn.Sequential(*[CGS_Block(base_dim * 2) for _ in range(num_blocks[1])])
        self.map2 = nn.Conv2d(base_dim * 2, targets[1], 3, 1, 1)

        # Stage 3
        self.up3 = nn.Conv2d(base_dim * 2 + targets[1], base_dim * 4, 1)
        self.stage3 = nn.Sequential(*[CGS_Block(base_dim * 4) for _ in range(num_blocks[2])])
        self.map3 = nn.Conv2d(base_dim * 4, targets[2], 3, 1, 1)

    def forward(self, x):
        fea = self.stem(x)

        fea1 = self.stage1(fea)
        out_22 = self.map1(fea1)

        fea2 = self.up2(torch.cat([fea1, out_22], dim=1))
        fea2 = self.stage2(fea2)
        out_55 = self.map2(fea2)

        fea3 = self.up3(torch.cat([fea2, out_55], dim=1))
        fea3 = self.stage3(fea3)
        out_110 = self.map3(fea3)

        return [out_22, out_55, out_110]





# 测试代码 (可直接运行验证维度是否正确)
if __name__ == '__main__':
    model = CGS_Net()
    x = torch.randn(2, 3, 128, 128)
    outs = model(x)
    print("Output shapes:")
    for i, out in enumerate(outs):
        print(f"Stage {i + 1}: {out.shape}")