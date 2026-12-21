"""Notebook-extracted trained architectures and DDPM sampler."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE_SIZE = 128


class Down(nn.Module):
    def __init__(self,ci,co):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(ci,co,4,2,1),nn.BatchNorm2d(co),nn.LeakyReLU(.2,True))
    def forward(self,x): return self.net(x)

class Up(nn.Module):
    def __init__(self,ci,co):
        super().__init__()
        self.net=nn.Sequential(nn.ConvTranspose2d(ci,co,4,2,1),nn.BatchNorm2d(co),nn.ReLU(True))
    def forward(self,x): return self.net(x)

class CVAE(nn.Module):
    def __init__(self,latent_dim=128,base=64):
        super().__init__(); self.latent_dim=latent_dim; self.base=base; b=base
        # posterior q(z | edge, shoe)
        self.posterior=nn.Sequential(Down(6,b),Down(b,b*2),Down(b*2,b*4),Down(b*4,b*8),Down(b*8,b*8))
        flat=b*8*4*4
        self.mu=nn.Linear(flat,latent_dim); self.logvar=nn.Linear(flat,latent_dim)
        self.fc=nn.Linear(latent_dim,flat)
        # edge encoder (its features are passed to the decoder at every scale)
        self.e1=Down(3,b); self.e2=Down(b,b*2); self.e3=Down(b*2,b*4)
        self.e4=Down(b*4,b*8); self.e5=Down(b*8,b*8)
        # decoder with skip connections
        self.u1=Up(b*8+b*8,b*8); self.u2=Up(b*8+b*8,b*4)
        self.u3=Up(b*4+b*4,b*2); self.u4=Up(b*2+b*2,b)
        self.out=nn.Sequential(nn.ConvTranspose2d(b+b,3,4,2,1),nn.Tanh())

    def encode(self,edge,shoe):
        h=self.posterior(torch.cat([edge,shoe],1)).flatten(1)
        return self.mu(h),self.logvar(h)

    def decode(self,edge,z):
        e1=self.e1(edge); e2=self.e2(e1); e3=self.e3(e2); e4=self.e4(e3); e5=self.e5(e4)
        zmap=self.fc(z).view(-1,self.base*8,4,4)
        x=self.u1(torch.cat([zmap,e5],1))
        x=self.u2(torch.cat([x,e4],1))
        x=self.u3(torch.cat([x,e3],1))
        x=self.u4(torch.cat([x,e2],1))
        return self.out(torch.cat([x,e1],1))

    def forward(self,edge,shoe):
        mu,lv=self.encode(edge,shoe)
        z=mu+torch.randn_like(mu)*torch.exp(.5*lv)
        return self.decode(edge,z),mu,lv

    def generate(self,edge,deterministic=True):
        z=torch.zeros(edge.size(0),self.latent_dim,device=edge.device) if deterministic else torch.randn(edge.size(0),self.latent_dim,device=edge.device)
        return self.decode(edge,z)


class UNetSkipConnectionBlock(nn.Module):
    def __init__(self, outer_nc, inner_nc, input_nc=None, submodule=None, innermost=False, outermost=False, use_dropout=False):
        super().__init__()
        self.outermost = outermost
        if input_nc is None:
            input_nc = outer_nc

        downconv = nn.Conv2d(input_nc, inner_nc, kernel_size=4, stride=2, padding=1, bias=False)
        downrelu = nn.LeakyReLU(0.2, True)
        downnorm = nn.BatchNorm2d(inner_nc)
        uprelu = nn.ReLU(True)
        upnorm = nn.BatchNorm2d(outer_nc)

        if outermost:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1)
            down = [downconv]
            up = [uprelu, upconv, nn.Tanh()]
            model = down + [submodule] + up
        elif innermost:
            upconv = nn.ConvTranspose2d(inner_nc, outer_nc, kernel_size=4, stride=2, padding=1, bias=False)
            down = [downrelu, downconv]
            up = [uprelu, upconv, upnorm]
            model = down + up
        else:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1, bias=False)
            down = [downrelu, downconv, downnorm]
            up = [uprelu, upconv, upnorm]
            if use_dropout:
                up.append(nn.Dropout(0.5))
            model = down + [submodule] + up

        self.model = nn.Sequential(*model)

    def forward(self, x):
        if self.outermost:
            return self.model(x)
        else:
            return torch.cat([x, self.model(x)], 1)

class Pix2PixGenerator(nn.Module):
    def __init__(self, in_c=3, out_c=3, nf=64):
        super().__init__()
        # Standard U-Net construction from innermost outwards (for 128x128 input)
        unet_block = UNetSkipConnectionBlock(nf * 8, nf * 8, input_nc=None, submodule=None, innermost=True)
        unet_block = UNetSkipConnectionBlock(nf * 8, nf * 8, input_nc=None, submodule=unet_block, use_dropout=True)
        unet_block = UNetSkipConnectionBlock(nf * 8, nf * 8, input_nc=None, submodule=unet_block, use_dropout=True)
        unet_block = UNetSkipConnectionBlock(nf * 4, nf * 8, input_nc=None, submodule=unet_block)
        unet_block = UNetSkipConnectionBlock(nf * 2, nf * 4, input_nc=None, submodule=unet_block)
        unet_block = UNetSkipConnectionBlock(nf, nf * 2, input_nc=None, submodule=unet_block)
        self.model = UNetSkipConnectionBlock(out_c, nf, input_nc=in_c, submodule=unet_block, outermost=True)

    def forward(self, x):
        return self.model(x)

class PatchGANDiscriminator(nn.Module):
    def __init__(self, in_c=6, nf=64):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(in_c, nf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(nf, nf*2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(nf*2),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(nf*2, nf*4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(nf*4),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(nf*4, nf*8, kernel_size=4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(nf*8),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(nf*8, 1, kernel_size=4, stride=1, padding=1)
        )

    def forward(self, x):
        return self.model(x)


# ======================================================================
# Conditional DCGAN (generator takes the edge map + a noise volume)
# ======================================================================

class ConditionalDCGANGenerator(nn.Module):
    def __init__(self, z_channels=16, base=32):
        super().__init__()
        self.z_channels = z_channels
        self.net = nn.Sequential(
            nn.Conv2d(3 + z_channels, base, 4, 2, 1), nn.LeakyReLU(.2, True),                                  # 64
            nn.Conv2d(base, base*2, 4, 2, 1, bias=False), nn.BatchNorm2d(base*2), nn.LeakyReLU(.2, True),      # 32
            nn.Conv2d(base*2, base*4, 4, 2, 1, bias=False), nn.BatchNorm2d(base*4), nn.LeakyReLU(.2, True),    # 16
            nn.Conv2d(base*4, base*8, 4, 2, 1, bias=False), nn.BatchNorm2d(base*8), nn.LeakyReLU(.2, True),    # 8
            nn.ConvTranspose2d(base*8, base*4, 4, 2, 1, bias=False), nn.BatchNorm2d(base*4), nn.ReLU(True),
            nn.ConvTranspose2d(base*4, base*2, 4, 2, 1, bias=False), nn.BatchNorm2d(base*2), nn.ReLU(True),
            nn.ConvTranspose2d(base*2, base, 4, 2, 1, bias=False), nn.BatchNorm2d(base), nn.ReLU(True),
            nn.ConvTranspose2d(base, 3, 4, 2, 1), nn.Tanh()
        )

    def forward(self, edge, z=None):
        if z is None:
            z = torch.randn(edge.size(0), self.z_channels, IMAGE_SIZE, IMAGE_SIZE, device=edge.device)
        elif z.ndim == 2:
            z = z[:, :, None, None].expand(-1, -1, IMAGE_SIZE, IMAGE_SIZE)
        return self.net(torch.cat([edge, z], 1))

class ConditionalDCGANDiscriminator(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(6, base, 4, 2, 1), nn.LeakyReLU(.2, True),
            nn.Conv2d(base, base*2, 4, 2, 1, bias=False), nn.BatchNorm2d(base*2), nn.LeakyReLU(.2, True),
            nn.Conv2d(base*2, base*4, 4, 2, 1, bias=False), nn.BatchNorm2d(base*4), nn.LeakyReLU(.2, True),
            nn.Conv2d(base*4, base*8, 4, 2, 1, bias=False), nn.BatchNorm2d(base*8), nn.LeakyReLU(.2, True),
            nn.Conv2d(base*8, 1, 4, 1, 1)
        )
    def forward(self, edge, image):
        return self.net(torch.cat([edge, image], 1))


# ======================================================================
# CycleGAN (edge -> shoe generator G_AB is the one used for inference)
# ======================================================================

class CycleResBlock(nn.Module):
    # Named CycleResBlock to avoid clashing with the DDPM ResBlock below.
    # Parameter names are unchanged, so checkpoints load as-is.
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c)
        )
    def forward(self, x):
        return x + self.net(x)

class CycleGenerator(nn.Module):
    def __init__(self, base=32, n_res=6):
        super().__init__()
        layers = [nn.ReflectionPad2d(3), nn.Conv2d(3, base, 7), nn.InstanceNorm2d(base), nn.ReLU(True)]
        c = base
        for _ in range(2):
            layers += [nn.Conv2d(c, c*2, 3, 2, 1), nn.InstanceNorm2d(c*2), nn.ReLU(True)]
            c *= 2
        layers += [CycleResBlock(c) for _ in range(n_res)]
        for _ in range(2):
            layers += [nn.ConvTranspose2d(c, c//2, 3, 2, 1, output_padding=1), nn.InstanceNorm2d(c//2), nn.ReLU(True)]
            c //= 2
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(c, 3, 7), nn.Tanh()]
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

class CycleDiscriminator(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, base, 4, 2, 1), nn.LeakyReLU(.2, True),
            nn.Conv2d(base, base*2, 4, 2, 1), nn.InstanceNorm2d(base*2), nn.LeakyReLU(.2, True),
            nn.Conv2d(base*2, base*4, 4, 2, 1), nn.InstanceNorm2d(base*4), nn.LeakyReLU(.2, True),
            nn.Conv2d(base*4, base*8, 4, 1, 1), nn.InstanceNorm2d(base*8), nn.LeakyReLU(.2, True),
            nn.Conv2d(base*8, 1, 4, 1, 1)
        )
    def forward(self, x):
        return self.net(x)


# ======================================================================
# Conditional DDPM
# ======================================================================

def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=-1)

class ResBlock(nn.Module):
    def __init__(self, ci, co, td, dropout=0.0):
        super().__init__()
        self.n1 = nn.GroupNorm(8, ci); self.c1 = nn.Conv2d(ci, co, 3, padding=1)
        self.t = nn.Linear(td, co)
        self.n2 = nn.GroupNorm(8, co); self.drop = nn.Dropout(dropout); self.c2 = nn.Conv2d(co, co, 3, padding=1)
        self.skip = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()
    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(F.silu(temb))[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return h + self.skip(x)

class AttnBlock(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(8, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1); self.proj = nn.Conv2d(c, c, 1)
    def forward(self, x):
        B, C, H, W = x.shape
        qkv = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, H * W).permute(1, 0, 2, 4, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]                                  # each: B, heads, N, d
        out = F.scaled_dot_product_attention(q, k, v)                      # B, heads, N, d
        out = out.permute(0, 1, 3, 2).reshape(B, C, H, W)
        return x + self.proj(out)

class CondUNet(nn.Module):
    def __init__(self, in_ch=6, out_ch=3, base=64, mult=(1, 2, 2, 4), num_res=2, attn_res=(16,), img=128, dropout=0.0):
        super().__init__()
        self.base = base; td = base * 4
        self.temb = nn.Sequential(nn.Linear(base, td), nn.SiLU(), nn.Linear(td, td))
        self.inc = nn.Conv2d(in_ch, base, 3, padding=1)

        self.down = nn.ModuleList(); chans = [base]; ch = base; res = img
        for li, m in enumerate(mult):
            for _ in range(num_res):
                blocks = [ResBlock(ch, base * m, td, dropout)]; ch = base * m
                if res in attn_res: blocks.append(AttnBlock(ch))
                self.down.append(nn.ModuleList(blocks)); chans.append(ch)
            if li != len(mult) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(ch, ch, 3, stride=2, padding=1)])); chans.append(ch); res //= 2

        self.mid1 = ResBlock(ch, ch, td, dropout); self.mid_attn = AttnBlock(ch); self.mid2 = ResBlock(ch, ch, td, dropout)

        self.up = nn.ModuleList()
        for li, m in reversed(list(enumerate(mult))):
            for i in range(num_res + 1):
                blocks = [ResBlock(ch + chans.pop(), base * m, td, dropout)]; ch = base * m
                if res in attn_res: blocks.append(AttnBlock(ch))
                if li != 0 and i == num_res:
                    blocks.append(nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'), nn.Conv2d(ch, ch, 3, padding=1)))
                    res *= 2
                self.up.append(nn.ModuleList(blocks))

        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, out_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    @staticmethod
    def _run(blocks, h, temb):
        for layer in blocks:
            h = layer(h, temb) if isinstance(layer, ResBlock) else layer(h)
        return h

    def forward(self, x, t):
        temb = self.temb(timestep_embedding(t, self.base))
        h = self.inc(x); hs = [h]
        for blocks in self.down:
            h = self._run(blocks, h, temb); hs.append(h)
        h = self.mid1(h, temb); h = self.mid_attn(h); h = self.mid2(h, temb)
        for blocks in self.up:
            h = torch.cat([h, hs.pop()], 1); h = self._run(blocks, h, temb)
        return self.out(h)


def cosine_betas(T, s=0.008):
    x = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((x + s) / (1 + s) * math.pi / 2) ** 2
    ac = f / f[0]
    return (1 - ac[1:] / ac[:-1]).clamp(max=0.999)

class GaussianDiffusion:
    def __init__(self, T, device):
        self.T = T; self.device = device
        self.betas = cosine_betas(T)                                   # float64, cpu
        self.ac = torch.cumprod(1 - self.betas, 0)                      # alpha_bar_t
        self.ac_d = self.ac.float().to(device)
        self.sqrt_ac = self.ac_d.sqrt(); self.sqrt_1mac = (1 - self.ac_d).sqrt()

    # ---------------- forward process ----------------
    def q_sample(self, x0, t, noise=None):
        noise = torch.randn_like(x0) if noise is None else noise
        return self.sqrt_ac[t][:, None, None, None] * x0 + self.sqrt_1mac[t][:, None, None, None] * noise, noise

    # ---------------- reverse process ----------------
    def _respace(self, steps):
        use = sorted(set(np.linspace(0, self.T - 1, steps).round().astype(int).tolist()))
        last, nb = 1.0, []
        for i in use:
            nb.append(1 - self.ac[i].item() / last); last = self.ac[i].item()
        nb = torch.tensor(nb, dtype=torch.float64)
        a = 1 - nb; acs = torch.cumprod(a, 0)
        acp = torch.cat([torch.ones(1, dtype=torch.float64), acs[:-1]])
        d = self.device
        return dict(ts=use,
                    ac=acs.float().to(d),
                    var=(nb * (1 - acp) / (1 - acs)).float().to(d),                 # posterior variance
                    c0=(nb * acp.sqrt() / (1 - acs)).float().to(d),                 # coef of x0_hat in posterior mean
                    ct=((1 - acp) * a.sqrt() / (1 - acs)).float().to(d))            # coef of x_t   in posterior mean

    @torch.no_grad()
    def sample(self, net, edge, steps=250, generator=None, amp=True):
        # DDPM ancestral sampling: x_T ~ N(0,I) -> ... -> x_0, conditioned on `edge`
        sch = self._respace(steps); B = edge.size(0)
        x = torch.randn(edge.shape, device=edge.device, generator=generator)
        for k in reversed(range(len(sch['ts']))):
            t = torch.full((B,), sch['ts'][k], device=edge.device, dtype=torch.long)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp and edge.is_cuda):
                eps = net(torch.cat([x, edge], 1), t)
            eps = eps.float()
            x0_hat = ((x - (1 - sch['ac'][k]).sqrt() * eps) / sch['ac'][k].sqrt()).clamp(-1, 1)
            mean = sch['c0'][k] * x0_hat + sch['ct'][k] * x
            x = mean + (sch['var'][k].sqrt() * torch.randn(x.shape, device=x.device, generator=generator) if k > 0 else 0)
        return x.clamp(-1, 1)