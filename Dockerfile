# Spasht backend: the full app (Gradio page + /api for the Vercel front end) in one container.
# Works on a Hugging Face Space (Docker SDK), Render, Railway, Fly.io or any machine with Docker.
#   docker build -t spasht .                                   (CPU)
#   docker build -t spasht --build-arg TORCH=cu124 .           (NVIDIA GPU)
FROM python:3.10-slim

ARG TORCH=cpu
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces run containers as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# PyTorch first, from the right index for this machine; the rest of requirements.txt then finds it installed.
RUN pip install --no-cache-dir --user torch==2.6.0 torchaudio==2.6.0 \
        --index-url https://download.pytorch.org/whl/${TORCH}
COPY --chown=user requirements.txt .
RUN grep -v -E '^(torch|torchaudio|sounddevice|jiwer|pytest)\b' requirements.txt > /tmp/req.txt \
    && pip install --no-cache-dir --user -r /tmp/req.txt

COPY --chown=user . .

# Reachable from outside the container, behind the host's HTTPS proxy. Set these as secrets on the host:
#   SPASHT_USERNAME, SPASHT_PASSWORD   login for the Gradio page (password: 12+ characters)
#   SPASHT_ALLOWED_HOSTS               the backend's own address, e.g. yourname-spasht.hf.space
#   SPASHT_CORS_ORIGINS                the Vercel site, e.g. https://spasht.vercel.app
ENV SPASHT_HOST=0.0.0.0 SPASHT_PORT=7860 SPASHT_BEHIND_PROXY=1
EXPOSE 7860
CMD ["python", "app.py"]
