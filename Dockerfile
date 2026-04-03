FROM python:3.12

WORKDIR /app

# python:3.12 (non-slim) already includes gcc, g++, curl and build tools
# No need to install additional packages

# Copy requirements and install Python packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create necessary directories from config/main.yaml
RUN mkdir -p \
    artifacts \
    signals \
    backtest/results/reports \
    backtest/results/bt_runner \
    backtest/results/bt_threshold_sim \
    backtest/logs \
    data_raw \
    production/reports \
    config

# Set environment variables for Cloudflare Access
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1
ENV STREAMLIT_SERVER_HEADLESS=true
ENV STREAMLIT_SERVER_ENABLE_CORS=false
ENV STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION=false

# Environment variables for admin access (will be set in docker-compose)
ENV ADMIN_EMAILS="admin@docdude.org"
ENV STREAMLIT_DEBUG=false

# Expose Streamlit port
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Command to run Streamlit with Cloudflare-friendly settings
CMD ["streamlit", "run", "web_frontend/streamlit_app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--server.enableCORS=false", \
     "--server.enableXsrfProtection=false", \
     "--browser.gatherUsageStats=false"]