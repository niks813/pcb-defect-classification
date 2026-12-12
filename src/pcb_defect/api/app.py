from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from pcb_defect.inference.predictor import PCBPredictor


predictor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the ONNX model once when the API starts."""
    global predictor

    predictor = PCBPredictor(backend="onnx")

    yield

    predictor = None


app = FastAPI(
    title="PCB Defect Classification API",
    description=(
        "Classify PCB defect ROI images into one of eight defect classes "
        "using a trained MobileNetV2 model with ONNX Runtime."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    """Check API and model availability."""

    return {
        "status": "healthy",
        "model_loaded": predictor is not None,
        "backend": "onnx",
    }


@app.post("/predict")
async def predict_defect(file: UploadFile = File(...)):
    """Predict the PCB defect class from an uploaded ROI image."""

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not available.",
        )

    try:
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty.",
            )

        image = Image.open(BytesIO(image_bytes))
        image.load()
        image = image.convert("RGB")

        result = predictor.predict(image)

        return {
            "filename": file.filename,
            "predicted_class": result["predicted_class"],
            "confidence": result["confidence"],
            "probabilities": result["probabilities"],
        }

    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid image.",
        )

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed.",
        ) from error

    finally:
        await file.close()