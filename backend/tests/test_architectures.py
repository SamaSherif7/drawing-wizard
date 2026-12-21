import torch
from app.models.architectures import CVAE, Pix2PixGenerator, CondUNet

def test_cvae_inference_shape():
    model=CVAE(latent_dim=128,base=64).eval()
    with torch.inference_mode():
        result=model.generate(torch.zeros(1,3,128,128),deterministic=True)
    assert result.shape==(1,3,128,128)

def test_pix2pix_inference_shape():
    model=Pix2PixGenerator(in_c=3,out_c=3,nf=64).eval()
    with torch.inference_mode(): result=model(torch.zeros(1,3,128,128))
    assert result.shape==(1,3,128,128)

def test_conditional_ddpm_unet_shape():
    model=CondUNet(in_ch=6,out_ch=3,base=48,mult=(1,2,2,4),num_res=2,attn_res=(16,),img=128).eval()
    with torch.inference_mode():
        result=model(torch.zeros(1,6,128,128),torch.zeros(1,dtype=torch.long))
    assert result.shape==(1,3,128,128)
