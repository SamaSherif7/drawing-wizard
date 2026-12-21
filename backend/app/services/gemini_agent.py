
import io
import json
import re
import shutil

from pathlib import Path
from datetime import datetime

from PIL import Image
from google import genai
from google.genai import types

from app.config import GEMINI_API_KEY, GEMINI_MODEL, MAX_RETRIES
from app.services.evaluation import evaluate_image


class AgentError(RuntimeError):
    pass


class DrawingWizardAgent:
    """
    Drawing Wizard:

    1. Generates images using available models.
    2. Deletes images from previous runs.
    3. Saves every generated image.
    4. Sends the original sketch and generated images to Gemini.
    5. Gemini evaluates realism and sketch consistency.
    6. Python calculates the weighted realism score.
    7. Selects the highest-scoring image.
    """

    # Realism evaluation weights
    WEIGHTS = {
        "anatomy": 0.30,
        "proportions": 0.25,
        "material_realism": 0.20,
        "sketch_consistency": 0.15,
        "artifact_quality": 0.10,
    }

    def __init__(self, adapters, load_errors):

        if not GEMINI_API_KEY:
            raise AgentError(
                "GEMINI_API_KEY is not set in backend/.env"
            )

        self.client = genai.Client(api_key=GEMINI_API_KEY)

        self.adapters = adapters
        self.load_errors = load_errors

        self.last = None
        self.attempts = []
        self.sketch = None

        self.output_root = Path(
            "generated_attempts"
        ).resolve()

        self.run_output_dir = None

    # --------------------------------------------------
    # Clean previous generated attempts
    # --------------------------------------------------

    def _clean_previous_attempts(self):

        if self.output_root.exists():

            print(
                "\n[Drawing Wizard] Deleting previous "
                "generated attempts..."
            )

            shutil.rmtree(self.output_root)

        self.output_root.mkdir(
            parents=True,
            exist_ok=True
        )

        print(
            "[Drawing Wizard] Previous attempts deleted."
        )

    # --------------------------------------------------
    # Save generated image
    # --------------------------------------------------

    def _save_image(self, image, model_name):

        safe_name = re.sub(
            r"[^a-zA-Z0-9_-]",
            "_",
            model_name
        )

        image_path = (
            self.run_output_dir / f"{safe_name}.png"
        )

        if not isinstance(image, Image.Image):
            raise AgentError(
                f"Expected PIL Image from {model_name}, "
                f"received {type(image).__name__}."
            )

        image.save(
            image_path,
            format="PNG"
        )

        print(
            f"[Drawing Wizard] Saved {model_name}: "
            f"{image_path}"
        )

        return str(image_path)

    # --------------------------------------------------
    # Generate an image
    # --------------------------------------------------

    def _generate(self, model_name):

        try:

            print(
                f"\n[Drawing Wizard] Generating with "
                f"{model_name}..."
            )

            image = self.adapters[model_name].generate(
                self.sketch
            )

            metrics = evaluate_image(
                self.sketch,
                image
            )

            image_path = self._save_image(
                image,
                model_name
            )

            attempt = {
                "model": model_name,
                "image": image,
                "image_path": image_path,
                "metrics": metrics,
                "realism_evaluation": None,
                "realism_score": None,
            }

            self.attempts.append(attempt)

            print(
                f"[Drawing Wizard] {model_name} generated."
                f"\nHeuristic score: {metrics['score']}"
            )

            return attempt

        except Exception as exc:

            print(
                f"[Drawing Wizard] {model_name} failed: {exc}"
            )

            return None

    # --------------------------------------------------
    # Gemini Vision evaluation
    # --------------------------------------------------

    def _evaluate_all_images(self):

        if not self.attempts:
            raise AgentError(
                "No generated images available for evaluation."
            )

        print(
            "\n[Drawing Wizard] Starting Gemini Vision "
            "realism evaluation..."
        )

        parts = []

        prompt = """
You are an expert footwear designer and product-image evaluator.

Your task is to determine which generated image looks MOST
like a real, physically manufactured object while remaining
faithful to the original input sketch.

You will receive:

1. The original object sketch.
2. Several generated object images.

Evaluate every generated image independently.

IMPORTANT:

Do not reward an image simply because it is sharp,
high contrast, colorful, or visually attractive.

A sharp image that does not resemble a real object
must receive a low score.

Evaluate the following five criteria:

1. ANATOMY (0-100):
   - Is the object clearly recognizable as a object?
   - Are the toe, heel, upper, sole, and opening correctly formed?
   - Are the object components connected naturally?
   - Does it resemble an actual manufactured object?

2. PROPORTIONS (0-100):
   - Are the toe and heel proportions realistic?
   - Is the sole thickness believable?
   - Are the upper and other components proportioned naturally?
   - Does the overall shape resemble real footwear?

3. MATERIAL REALISM (0-100):
   - Do leather, fabric, rubber, or other materials look believable?
   - Are textures and reflections physically plausible?
   - Does the image resemble a real object product photograph?

4. SKETCH CONSISTENCY (0-100):
   - Does the generated image preserve the original object type?
   - Does it preserve the silhouette and overall structure?
   - Are important details from the sketch retained?

5. ARTIFACT QUALITY (0-100):
   - Are there malformed parts?
   - Are there strange textures or unnatural distortions?
   - Are there disconnected or duplicated object components?
   - Higher scores mean fewer visible artifacts.

IMPORTANT EVALUATION RULES:


- Do not reward unrealistic anatomy because of good image quality.
- Evaluate the actual visible image, not the model name.
- Do not assume that a particular model is better.
- Compare all images using the same standards.
- Do not invent details that are not visible.
- If the image is ambiguous, give it a lower score.
- If an image is visually realistic but does not match the
  original sketch, penalize its sketch consistency.

Return ONLY valid JSON in this format:

{
  "evaluations": [
    {
      "image_id": "A",
      "anatomy": 85,
      "proportions": 90,
      "material_realism": 80,
      "sketch_consistency": 95,
      "artifact_quality": 85,
      "explanation": "Explanation of the visible object quality."
    }
  ],
  "comparison": "Compare the generated images.",
  "winner": "A",
  "winner_reason": "Explain why this image is the most realistic one."
}

Include exactly one evaluation for every supplied image.
All scores must be integers between 0 and 100.
The winner must be one of the supplied image IDs.
"""

        parts.append(
            types.Part(text=prompt)
        )

        # Attach original sketch
        sketch_buffer = io.BytesIO()

        self.sketch.save(
            sketch_buffer,
            format="PNG"
        )

        parts.append(
            types.Part(
                text="ORIGINAL INPUT SKETCH:"
            )
        )

        parts.append(
            types.Part(
                inline_data=types.Blob(
                    mime_type="image/png",
                    data=sketch_buffer.getvalue()
                )
            )
        )

        # Attach every generated image
        image_id_to_attempt = {}

        for index, attempt in enumerate(self.attempts):

            image_id = chr(65 + index)

            image_id_to_attempt[image_id] = attempt

            image_buffer = io.BytesIO()

            attempt["image"].save(
                image_buffer,
                format="PNG"
            )

            parts.append(
                types.Part(
                    text=(
                        f"GENERATED IMAGE {image_id}. "
                        "Evaluate this image."
                    )
                )
            )

            parts.append(
                types.Part(
                    inline_data=types.Blob(
                        mime_type="image/png",
                        data=image_buffer.getvalue()
                    )
                )
            )

        # Ask Gemini to evaluate all images together
        response = self.client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                types.Content(
                    role="user",
                    parts=parts
                )
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1
            )
        )

        if not response.text:
            raise AgentError(
                "Gemini returned an empty evaluation."
            )

        try:

            evaluation = json.loads(response.text)

        except json.JSONDecodeError as exc:

            raise AgentError(
                "Gemini returned invalid evaluation JSON: "
                + str(exc)
            )

        return evaluation, image_id_to_attempt

    # --------------------------------------------------
    # Calculate weighted realism score
    # --------------------------------------------------

    def _calculate_realism_score(self, evaluation):

        score = 0

        for metric, weight in self.WEIGHTS.items():

            value = evaluation.get(metric)

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
            ):
                raise AgentError(
                    f"Invalid Gemini score for {metric}."
                )

            if not 0 <= value <= 100:
                raise AgentError(
                    f"Score for {metric} must be between 0 and 100."
                )

            score += value * weight

        return round(score, 2)

    # --------------------------------------------------
    # Validate and apply Gemini evaluation
    # --------------------------------------------------

    def _apply_evaluation(
        self,
        evaluation,
        image_id_to_attempt
    ):

        results = evaluation.get("evaluations")

        if not isinstance(results, list):
            raise AgentError(
                "Gemini evaluation is missing its evaluations list."
            )

        received_ids = set()

        for result in results:

            image_id = result.get("image_id")

            if image_id not in image_id_to_attempt:
                raise AgentError(
                    f"Unknown image ID returned by Gemini: {image_id}"
                )

            if image_id in received_ids:
                raise AgentError(
                    f"Duplicate evaluation for image {image_id}."
                )

            received_ids.add(image_id)

            attempt = image_id_to_attempt[image_id]

            realism_score = self._calculate_realism_score(
                result
            )

            attempt["realism_evaluation"] = result
            attempt["realism_score"] = realism_score

        expected_ids = set(image_id_to_attempt.keys())

        if received_ids != expected_ids:
            raise AgentError(
                "Gemini did not evaluate every generated image."
            )

        # Python calculates the winner using weighted scores
        best = max(
            self.attempts,
            key=lambda x: x["realism_score"]
        )

        comparison = evaluation.get(
            "comparison",
            ""
        )

        winner_reason = evaluation.get(
            "winner_reason",
            ""
        )

        return best, comparison, winner_reason

    # --------------------------------------------------
    # Main execution
    # --------------------------------------------------

    def run(self, sketch: Image.Image):

        self.sketch = sketch.convert("RGB").resize(
            (128, 128),
            Image.Resampling.BICUBIC
        )

        self.last = None
        self.attempts = []

        # ----------------------------------------------
        # Clean previous generated attempts
        # ----------------------------------------------

        self._clean_previous_attempts()

        # ----------------------------------------------
        # Create unique directory for current run
        # ----------------------------------------------

        run_id = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        self.run_output_dir = (
            self.output_root / run_id
        )

        self.run_output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        available = list(self.adapters)

        if not available:
            raise AgentError(
                "No model checkpoints loaded. "
                + "; ".join(
                    f"{k}: {v}"
                    for k, v in self.load_errors.items()
                )
            )

        print("\n===================================")
        print("       DRAWING WIZARD")
        print("===================================")

        print(f"Available models: {available}")
        print(f"Maximum generations: {MAX_RETRIES}")
        print(f"Output directory: {self.run_output_dir}")

        # Generate all available models, up to three
        # Generate all available models
        models_to_generate = available

        print(
            f"\nModels to generate: {models_to_generate}"
        )

        for model_name in models_to_generate:

            self._generate(model_name)

        if not self.attempts:
            raise AgentError(
                "All model generations failed. "
                "Check your model adapters and checkpoints."
            )

        # ----------------------------------------------
        # Evaluate all generated images with Gemini
        # ----------------------------------------------

        evaluation, image_id_to_attempt = (
            self._evaluate_all_images()
        )

        best, comparison, winner_reason = (
            self._apply_evaluation(
                evaluation,
                image_id_to_attempt
            )
        )

        self.last = best

        # ----------------------------------------------
        # Print evaluation results
        # ----------------------------------------------

        print("\n===================================")
        print("       REALISM EVALUATION")
        print("===================================")

        for attempt in self.attempts:

            result = attempt["realism_evaluation"]

            print(
                f"\nModel: {attempt['model']}"
                f"\nRealism score: {attempt['realism_score']}/100"
                f"\nAnatomy: {result['anatomy']}"
                f"\nProportions: {result['proportions']}"
                f"\nMaterial realism: {result['material_realism']}"
                f"\nSketch consistency: {result['sketch_consistency']}"
                f"\nArtifact quality: {result['artifact_quality']}"
                f"\nExplanation: {result['explanation']}"
                f"\nImage: {attempt['image_path']}"
            )

        # ----------------------------------------------
        # Print selected result
        # ----------------------------------------------

        print("\n===================================")
        print("          SELECTED MODEL")
        print("===================================")

        print(f"Model: {best['model']}")
        print(f"Realism score: {best['realism_score']}/100")
        print(f"Image: {best['image_path']}")

        print("\nGemini comparison:")
        print(comparison)

        print("\nWinner reason:")
        print(winner_reason)

        print("\nAll current images saved in:")
        print(self.run_output_dir)

        print("===================================\n")

        # ----------------------------------------------
        # Final API result
        # ----------------------------------------------

        return {
            "image": best["image"],
            "image_path": best["image_path"],
            "output_directory": str(self.run_output_dir),

            "model": best["model"],

            # Existing heuristic metrics
            "metrics": best["metrics"],

            # New realism evaluation
            "realism_score": best["realism_score"],
            "realism_evaluation": best["realism_evaluation"],

            "reason": winner_reason,
            "comparison": comparison,

            # Evaluation history
            "attempts": [
                {
                    "model": attempt["model"],
                    "image_path": attempt["image_path"],
                    "metrics": attempt["metrics"],
                    "realism_score": attempt["realism_score"],
                    "realism_evaluation": attempt[
                        "realism_evaluation"
                    ],
                }
                for attempt in self.attempts
            ],

            "accepted_by_agent": True
        }
