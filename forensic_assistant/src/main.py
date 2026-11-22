# asdasd/src/main.py
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import base64
from io import BytesIO
import traceback
import logging
import os

# Import your existing modules (these should be present in src/)
from nlp_module import NLPModule
from profiling_module import ProfilingModule
from attribute_extraction_module import AttributeExtractionModule
from image_generation_module import ImageGenerationModule
from bias_verification_module import BiasVerificationModule
from PIL import Image

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("forensic_assistant")

# Create Flask app
app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

# Initialize modules once at startup
logger.info("Initializing modules...")
# Adjust model paths if needed (same as your CLI)
profiling_model_path = "./results/profiling_model"
sentiment_model_path = "./results/sentiment_model"

try:
    nlp_module = NLPModule()
    profiling_module = ProfilingModule(sentiment_model_path=sentiment_model_path,
                                       profiling_model_path=profiling_model_path)
    attribute_extraction_module = AttributeExtractionModule()
    image_generation_module = ImageGenerationModule()
    bias_verification_module = BiasVerificationModule()
    logger.info("Modules initialized successfully.")
except Exception as e:
    logger.exception("Failed to initialize one or more modules: %s", e)
    # allow app to start but future calls will return errors

@app.route("/", methods=["GET"])
def home():
    # Serve the frontend index.html (place it in src/templates/index.html)
    return render_template("index.html")

def pil_to_base64_png(img: Image.Image) -> str:
    """Convert PIL Image to base64-encoded PNG string (no header)."""
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")

@app.route("/api/forensic/generate", methods=["POST"])
def api_generate():
    try:
        data = request.get_json(force=True)
        description = data.get("description", "")
        if not description or not isinstance(description, str):
            return jsonify({"error": "Missing or invalid 'description' field"}), 400

        logger.info("Received generation request: %s", description[:200])

        # 1) NLP Processing (optional logging)
        try:
            nlp_output = nlp_module.process_text(description)
            # nlp_output may be a tensor/np array; we won't send it to client, only log shape if available
            try:
                shape = getattr(nlp_output, "shape", None)
                logger.info("NLP module output shape: %s", shape)
            except Exception:
                pass
        except Exception as e:
            logger.exception("NLP module failed: %s", e)
            # continue - not fatal

        # 2) Attribute extraction
        attributes = {}
        try:
            attributes = attribute_extraction_module.extract_attributes(description)
        except Exception as e:
            logger.exception("Attribute extraction failed: %s", e)
            attributes = {}

        # 3) Sentiment and psychological profiling
        sentiment = {}
        psychological_profile = {}
        try:
            sentiment = profiling_module.get_sentiment(description)
        except Exception as e:
            logger.exception("Sentiment failed: %s", e)
            sentiment = {"label": "unknown", "score": 0.0}

        try:
            psychological_profile = profiling_module.get_psychological_profile(description)
        except Exception as e:
            logger.exception("Profiling failed: %s", e)
            psychological_profile = {"traits": "", "confidence": 0.0}

        # 4) Image generation (expected to return a PIL Image)
        generated_image = None
        image_b64 = ""
        try:
            # image_generation_module.generate_image(text_description, attributes)
            generated_image = image_generation_module.generate_image(description, attributes)
            if isinstance(generated_image, Image.Image):
                image_b64 = pil_to_base64_png(generated_image)
            else:
                # if module returns path or np array - attempt a few fallbacks
                if isinstance(generated_image, str) and os.path.exists(generated_image):
                    with open(generated_image, "rb") as f:
                        image_b64 = base64.b64encode(f.read()).decode("utf-8")
                else:
                    logger.warning("Generated image is not a PIL.Image or valid path. Value: %s", type(generated_image))
                    image_b64 = ""
        except Exception as e:
            logger.exception("Image generation failed: %s", e)
            image_b64 = ""

        # 5) Bias detection and consistency score
        bias_report = {"bias_detected": False, "details": []}
        consistency_score = 0.0
        try:
            # verify_image_text_consistency may require PIL Image and string
            if generated_image is not None and isinstance(generated_image, Image.Image):
                consistency_score = bias_verification_module.verify_image_text_consistency(generated_image, description)
            else:
                # If no image, set a default low confidence
                consistency_score = 0.0
        except Exception as e:
            logger.exception("Consistency check failed: %s", e)
            consistency_score = 0.0

        try:
            # detect_bias may accept image+attributes or description - your implementation used (generated_image, attributes)
            bias_report = bias_verification_module.detect_bias(generated_image, attributes)
            # ensure minimal keys exist
            if not isinstance(bias_report, dict):
                bias_report = {"bias_detected": False, "details": []}
            bias_report.setdefault("bias_detected", False)
            bias_report.setdefault("details", [])
        except Exception as e:
            logger.exception("Bias detection failed: %s", e)
            bias_report = {"bias_detected": False, "details": []}

        # 6) If bias detected, attempt mitigation (may return PIL Image)
        mitigated_b64 = None
        try:
            if bias_report.get("bias_detected"):
                mitigated_img = bias_verification_module.mitigate_bias(generated_image, bias_report)
                if isinstance(mitigated_img, Image.Image):
                    mitigated_b64 = pil_to_base64_png(mitigated_img)
                else:
                    # fallback if returned a path
                    if isinstance(mitigated_img, str) and os.path.exists(mitigated_img):
                        with open(mitigated_img, "rb") as f:
                            mitigated_b64 = base64.b64encode(f.read()).decode("utf-8")
        except Exception as e:
            logger.exception("Bias mitigation failed: %s", e)
            mitigated_b64 = None

        # 7) Generate verification report text (if available)
        verification_report = ""
        try:
            verification_report = bias_verification_module.generate_verification_report(consistency_score, bias_report)
        except Exception as e:
            logger.exception("Verification report generation failed: %s", e)
            verification_report = ""

        # Final JSON response
        response = {
            "image": image_b64,
            "attributes": attributes,
            "sentiment": sentiment,
            "psychological_profile": psychological_profile,
            "consistency_score": float(consistency_score) if isinstance(consistency_score, (float, int)) else 0.0,
            "bias_report": bias_report,
            "verification_report": verification_report
        }

        # include mitigated image b64 if available
        if mitigated_b64:
            response["mitigated_image"] = mitigated_b64

        return jsonify(response)

    except Exception as e:
        logger.exception("Unhandled error in /api/forensic/generate: %s", e)
        tb = traceback.format_exc()
        return jsonify({"error": "Internal server error", "traceback": tb}), 500

if __name__ == "__main__":
    # When running directly, start the Flask dev server.
    # In production, use gunicorn/uvicorn as appropriate.
    app.run(host="127.0.0.1", port=5000, debug=True)
