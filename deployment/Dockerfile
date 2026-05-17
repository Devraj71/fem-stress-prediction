FROM python:3.10-slim

WORKDIR /app

# Install dependencies (opencv-python-headless handles cv2 without needing system UI libs)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code and ONNX model
COPY . .

# Expose the FastAPI port
EXPOSE 8000

# Start the uvicorn server
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
