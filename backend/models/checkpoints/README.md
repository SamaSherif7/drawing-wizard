Copy your trained checkpoint files into this directory:
- cvae_best.pt
- best_generator.pt
- best_ema.pt

Expected notebook checkpoint structures:
- CVAE: {"state_dict": model.state_dict(), "image_size": 128, "latent_dim": 128}
- Pix2Pix: raw Pix2PixGenerator state_dict (torch.save(netG.state_dict(), ...))
- DDPM: {"ema_state_dict": ema.state_dict(), "epoch": ..., "val_loss": ..., "cfg": {"base": 48, "mult": (1,2,2,4), "num_res": 2, "attn_res": (16,), "T": 1000}}
