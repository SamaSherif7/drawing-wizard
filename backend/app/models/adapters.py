from pathlib import Path
from abc import ABC, abstractmethod
from typing import Any
import torch
from PIL import Image
from torchvision import transforms
from .architectures import (
    CVAE,
    Pix2PixGenerator,
    CondUNet,
    GaussianDiffusion,
    ConditionalDCGANGenerator,
    CycleGenerator,
    IMAGE_SIZE,
)

class ModelLoadError(RuntimeError): pass

def _load(path: Path, device: torch.device):
    if not path.is_file():
        raise ModelLoadError(f"Checkpoint missing: {path}. Place the trained checkpoint at this exact path.")
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)

def _state(ckpt: Any, keys: tuple[str, ...]):
    if isinstance(ckpt, dict):
        for key in keys:
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
        # Raw state_dict is accepted only when it looks like one.
        if ckpt and all(torch.is_tensor(v) for v in ckpt.values()):
            return ckpt
    raise ModelLoadError(f"Unsupported checkpoint structure. Expected one of: {keys}")

class BaseAdapter(ABC):
    name = "base"
    def __init__(self, device: str):
        self.device = torch.device(device)
        self.model = None
    def ready(self): return self.model is not None
    def _input(self, image: Image.Image):
        image = image.convert("RGB").resize((128,128), Image.Resampling.BICUBIC)
        x = transforms.ToTensor()(image).unsqueeze(0).to(self.device)
        return x * 2 - 1
    @torch.inference_mode()
    def generate(self, image: Image.Image) -> Image.Image:
        if not self.ready(): raise ModelLoadError(f"{self.name} checkpoint could not be loaded.")
        edge = self._input(image)
        self.model.eval()
        output = self._generate(edge).float().clamp(-1,1)
        arr = ((output[0].permute(1,2,0).cpu().numpy() + 1) * 127.5).round().clip(0,255).astype("uint8")
        return Image.fromarray(arr, "RGB")
    @abstractmethod
    def _generate(self, edge): ...

class CVAEAdapter(BaseAdapter):
    name = "CVAE"
    def __init__(self, device, path):
        super().__init__(device)
        ckpt = _load(path, self.device)
        latent = int(ckpt.get("latent_dim",128)) if isinstance(ckpt,dict) else 128
        self.model = CVAE(latent_dim=latent, base=64).to(self.device)
        self.model.load_state_dict(_state(ckpt,("state_dict",)))
        self.model.eval()
    def _generate(self, edge): return self.model.generate(edge, deterministic=True)

class Pix2PixAdapter(BaseAdapter):
    name = "Pix2Pix"
    def __init__(self, device, path):
        super().__init__(device)
        ckpt = _load(path, self.device)
        self.model = Pix2PixGenerator(in_c=3,out_c=3,nf=64).to(self.device)
        self.model.load_state_dict(_state(ckpt,("state_dict","generator_state_dict")))
        self.model.eval()
    def _generate(self, edge): return self.model(edge)

class DDPMAdapter(BaseAdapter):
    name = "Conditional DDPM"
    def __init__(self, device, path):
        super().__init__(device)
        ckpt = _load(path, self.device)
        cfg = ckpt.get("cfg", {}) if isinstance(ckpt,dict) else {}
        base = int(cfg.get("base",48)); mult = tuple(cfg.get("mult",(1,2,2,4)))
        num_res = int(cfg.get("num_res",2)); attn = tuple(cfg.get("attn_res",(16,)))
        timesteps = int(cfg.get("T",1000))
        self.model = CondUNet(in_ch=6,out_ch=3,base=base,mult=mult,num_res=num_res,attn_res=attn,img=128).to(self.device)
        self.model.load_state_dict(_state(ckpt,("ema_state_dict",)))
        self.model.eval()
        self.diffusion = GaussianDiffusion(timesteps, self.device)
        self.sample_steps = min(250, timesteps)
    def _generate(self, edge):
        generator = torch.Generator(device=self.device).manual_seed(torch.seed())
        return self.diffusion.sample(self.model, edge, steps=self.sample_steps, generator=generator, amp=self.device.type=="cuda")

class ConditionalDCGANAdapter(BaseAdapter):
    name = "Conditional DCGAN"
    def __init__(self, device, path):
        super().__init__(device)
        ckpt = _load(path, self.device)
        self.model = ConditionalDCGANGenerator(z_channels=16, base=32).to(self.device)
        self.model.load_state_dict(_state(ckpt,("state_dict","generator_state_dict")))
        self.model.eval()
    def _generate(self, edge):
        # Same deterministic setting used for evaluation in the notebook: z = 0.
        z = torch.zeros(edge.size(0), self.model.z_channels, IMAGE_SIZE, IMAGE_SIZE, device=edge.device)
        return self.model(edge, z=z)

class CycleGANAdapter(BaseAdapter):
    name = "CycleGAN"
    def __init__(self, device, path):
        super().__init__(device)
        ckpt = _load(path, self.device)
        # The checkpoint's "state_dict" holds G_AB (edge -> shoe).
        self.model = CycleGenerator(base=32, n_res=6).to(self.device)
        self.model.load_state_dict(_state(ckpt,("state_dict","G_AB_state_dict")))
        self.model.eval()
    def _generate(self, edge): return self.model(edge)

def load_adapters(device: str, checkpoint_dir: Path):
    paths = {
      "CVAE": checkpoint_dir/"cvae_best.pt",
      "Pix2Pix": checkpoint_dir/"best_generator.pt",
      "Conditional DDPM": checkpoint_dir/"best_ema.pt",
      "Conditional DCGAN": checkpoint_dir/"conditional_dcgan_best.pt",
      "CycleGAN": checkpoint_dir/"cyclegan_best.pt",
    }
    classes = {
      "CVAE": CVAEAdapter,
      "Pix2Pix": Pix2PixAdapter,
      "Conditional DDPM": DDPMAdapter,
      "Conditional DCGAN": ConditionalDCGANAdapter,
      "CycleGAN": CycleGANAdapter,
    }
    loaded, errors = {}, {}
    for name, cls in classes.items():
        try: loaded[name] = cls(device, paths[name])
        except Exception as exc: errors[name] = str(exc)
    return loaded, errors