FROM python:3.10-slim

# Install dependency sistem yang dibutuhkan MediaPipe & OpenCV
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements dan install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy semua file
COPY . .

# Hugging Face Spaces pakai port 7860
EXPOSE 7860

# Jalankan app
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]