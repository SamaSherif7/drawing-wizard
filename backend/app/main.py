from contextlib import asynccontextmanager
from io import BytesIO
import base64

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from PIL import Image, UnidentifiedImageError

from app.config import CHECKPOINT_DIR, DEVICE
from app.models.adapters import load_adapters
from app.services.gemini_agent import DrawingWizardAgent, AgentError


state = {}

# Models output 128x128 images; upscale for display so they are not blurry
# when the browser stretches them.
OUTPUT_SIZE = 512


@asynccontextmanager
async def lifespan(app: FastAPI):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    adapters, errors = load_adapters(DEVICE, CHECKPOINT_DIR)

    state["adapters"] = adapters
    state["errors"] = errors

    yield


app = FastAPI(
    title="Drawing Wizard API",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "models": {
            name: "loaded"
            for name in state.get("adapters", {})
        },
        "checkpoint_errors": state.get("errors", {})
    }


@app.post("/api/generate")
async def generate(file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=415,
            detail="Upload a valid image file."
        )

    raw = await file.read()

    if len(raw) > 12 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image must be 12 MB or smaller."
        )

    try:
        image = Image.open(BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Could not decode uploaded image."
        )

    try:
        agent = DrawingWizardAgent(
            state["adapters"],
            state["errors"]
        )

        result = agent.run(image)

    except AgentError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Generation failed: {exc}"
        )

    # Upscale for display only (the saved attempts stay at native size).
    display_image = result["image"].resize(
        (OUTPUT_SIZE, OUTPUT_SIZE),
        Image.Resampling.LANCZOS
    )

    output = BytesIO()
    display_image.save(output, format="PNG")

    image_base64 = base64.b64encode(output.getvalue()).decode("ascii")

    return {
        "image_base64": image_base64,
        "model": result["model"],
        "metrics": result["metrics"],
        "realism_score": result["realism_score"],
        "realism_evaluation": result["realism_evaluation"],
        "reason": result["reason"],
        "comparison": result["comparison"],
        "attempts": result["attempts"],
        "accepted_by_agent": result["accepted_by_agent"]
    }


@app.get("/")
def root():
    return {
        "service": "Drawing Wizard",
        "docs": "/docs"
    }