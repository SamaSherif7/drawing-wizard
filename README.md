# Drawing Wizard — Sketch-to-Shoe Generation

A full-stack Angular 19 + FastAPI/PyTorch application. Upload one shoe edge-map and click **Generate**. A Gemini tool-calling agent visually inspects the sketch, chooses among your trained CVAE, Pix2Pix, and conditional DDPM checkpoints, runs inference, evaluates the result, and can retry with another model.

## Important model provenance

The model architecture code in `backend/app/models/architectures.py` is extracted from the uploaded notebook `Drawing_Wizard_with_Person3_Diffusion_(1) (1) (1).ipynb`.

Notebook-specific settings preserved:
- Input and output: RGB, 128×128, normalized from `[0,255]` to `[-1,1]`.
- Paired source images: left half is edge map, right half is shoe target; resize uses PIL bicubic.
- CVAE: `latent_dim=128`, `base=64`; deterministic inference uses `z=0`.
- Pix2Pix: U-Net skip generator, `nf=64`, `tanh` output; inference is a single forward pass.
- Conditional DDPM: conditional U-Net takes `[x_t || edge]` (6 channels), base 48, multipliers `(1,2,2,4)`, 2 residual blocks per level, attention at 16×16, cosine schedule with T=1000, EMA checkpoint, 250-step respaced ancestral sampling.
- Checkpoint formats are loaded according to the notebook's actual save statements (details below).

## 1. Add your checkpoints

Create/use `backend/models/checkpoints/` and place these exact files there:

| Filename | Notebook save structure |
|---|---|
| `cvae_best.pt` | Dict containing `state_dict`, `image_size`, `latent_dim` |
| `best_generator.pt` | Raw `netG.state_dict()` |
| `best_ema.pt` | Dict containing `ema_state_dict`, `epoch`, `val_loss`, `cfg` |

The app loads the checkpoints at backend startup. `/api/health` reports loaded models and checkpoint errors. Missing checkpoint files are not replaced by mock models.

## 2. Gemini API key

```bash
cd backend
cp .env.example .env
```

Edit `backend/.env` and set `GEMINI_API_KEY` to your Google AI Studio API key. Never commit `.env`. `GEMINI_MODEL` defaults to `gemini-2.5-flash`; `TORCH_DEVICE` can be `cuda` or `cpu`.

## 3. Backend setup

Python 3.11 is recommended.

```bash
cd backend
python -m venv .venv
# Windows CMD:
.venv\Scripts\activate.bat
# macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

API docs: http://localhost:8000/docs  
Health/checkpoint status: http://localhost:8000/api/health

Install a PyTorch build matching your machine if the default pip resolver does not select the correct CUDA wheel. CPU inference works but DDPM will be slow.

## 4. Frontend setup

In another terminal:

```bash
cd frontend
npm install
npm start
```

Open http://localhost:4200.

## 5. Agent workflow

1. Gemini receives the uploaded sketch as an image and analyzes its visible structure.
2. Gemini calls `generate_image(model_name, reason)` for one available trained model.
3. The backend executes the corresponding actual PyTorch checkpoint inference.
4. The backend computes reference-free diagnostics: edge alignment, Laplacian sharpness, contrast, clipped-pixel fraction, and a combined heuristic score.
5. Gemini calls `evaluate_image`, receives diagnostics and the generated image for visual inspection, then accepts or retries with another model.
6. At most three model generations are made. If Gemini fails to explicitly finish after generating, the backend returns the attempt with the highest heuristic score and marks `accepted_by_agent=false`.

The numerical score is a lightweight heuristic, **not FID, SSIM, a learned perceptual metric, or proof that the output is semantically correct**. Gemini's visual judgment is part of the selection loop. No ground-truth shoe image exists at inference time, so paired-reference metrics such as MAE/SSIM/PSNR/FID cannot be computed for a single uploaded sketch.

## 6. API

`POST /api/generate` — multipart form field `file` containing the edge-map image.

Response includes:
- `image_base64` (PNG)
- selected `model`
- `metrics`
- agent `reason`
- `attempts` and `accepted_by_agent`

## 7. Notes and limitations

- The backend does not train models; it performs inference using the checkpoints you supply.
- All three model architectures and their inference-time settings are taken from the notebook. The DDPM inference uses the notebook's `P3_SAMPLE_STEPS=250`.
- Gemini API access, model availability, network connectivity, and quota are external dependencies.
- Angular frontend calls `http://localhost:8000`. Change this URL in `frontend/src/app/app.component.ts` if deploying elsewhere.
- For production, configure CORS for your deployed frontend origin, add authentication/rate limiting, and keep uploaded images private.
