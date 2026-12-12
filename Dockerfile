FROM python:3.11-slim

WORKDIR /app

# Install CPU-only PyTorch and compatible torchvision.
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.15.0+cpu \
    torchvision==0.29.2+cpu

# Install project dependencies.
COPY pyproject.toml .
COPY src/ ./src/

RUN pip install --no-cache-dir -e .

# Copy the trained model artifacts required for inference.
COPY models/mobilenet_v2/best_padding_25.pth ./models/mobilenet_v2/
COPY models/mobilenet_v2/best_padding_25.onnx ./models/mobilenet_v2/
COPY models/mobilenet_v2/best_padding_25.onnx.data ./models/mobilenet_v2/

EXPOSE 8000

CMD ["uvicorn", "pcb_defect.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
