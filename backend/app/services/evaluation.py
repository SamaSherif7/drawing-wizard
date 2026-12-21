import numpy as np
from PIL import Image, ImageFilter, ImageStat
from skimage.metrics import structural_similarity
def evaluate_image(sketch: Image.Image, generated: Image.Image):
    """Reference-free visual diagnostics plus edge/shape consistency indicators."""
    out = generated.convert("RGB").resize((128,128))
    gray = np.asarray(out.convert("L"), dtype=np.float32)
    edges = np.asarray(sketch.convert("L").resize((128,128)), dtype=np.float32)
    # Sharpness via variance of Laplacian; contrast and clipping detect collapsed outputs.
    lap = np.asarray(out.convert("L").filter(ImageFilter.FIND_EDGES),dtype=np.float32)
    sharpness = float(lap.var())
    contrast = float(gray.std())
    saturation = float(np.mean((gray < 5) | (gray > 250)))
    # A coarse spatial correspondence score: generated luminance gradients vs sketch edge strength.
    ge = np.asarray(out.convert("L").filter(ImageFilter.FIND_EDGES),dtype=np.float32)
    edge = 255.0 - edges  # sketch strokes are dark on a white background
    edge = edge / (edge.max() + 1e-6); ge = ge / (ge.max() + 1e-6)
    alignment = float((edge * ge).sum() / (np.sqrt((edge**2).sum()*(ge**2).sum()) + 1e-8))
    # Heuristic quality score, not a trained perceptual metric or a guarantee of correctness.
    sharp_score = min(sharpness / 1800.0, 1.0)
    contrast_score = min(contrast / 65.0, 1.0)
    score = 100 * (0.45*alignment + 0.35*sharp_score + 0.20*contrast_score) * (1-0.35*saturation)
    return {"score":round(float(score),2),"edge_alignment":round(alignment,4),
            "sharpness_laplacian_variance":round(sharpness,2),"contrast_std":round(contrast,2),
            "near_clipped_pixel_fraction":round(saturation,4),
            "method":"reference-free heuristic; not FID/SSIM and not a clinical or semantic guarantee"}
