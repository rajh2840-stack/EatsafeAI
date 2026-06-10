import os
import sys
import logging
import argparse
from pathlib import Path
import subprocess

sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EatSafeApplication:
    def __init__(self):
        self.base_dir = Path(__file__).parent
        self.api_process = None
        self.frontend_process = None

    def setup_directories(self):
        dirs = ['data', 'data/uploads', 'models', 'database']
        for d in dirs:
            dir_path = self.base_dir / d
            dir_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Directory ready: {dir_path}")

    def initialize_models(self):
        logger.info("Initializing ML models...")
        from src.ml.classifier import HealthClassifier
        classifier = HealthClassifier()
        classifier.train()
        model_path = self.base_dir / 'models' / 'health_classifier.pkl'
        classifier.save_model(str(model_path))
        logger.info("ML models initialized successfully")

    def _run_api_server(self, port: int):
        logger.info(f"Starting API server on 0.0.0.0:{port}...")
        cmd = [
            sys.executable, "-m", "uvicorn", "src.api.main:app",
            "--host", "0.0.0.0", "--port", str(port)
        ]
        self.api_process = subprocess.Popen(cmd, cwd=self.base_dir)

    def _run_frontend_server(self, port: int):
        logger.info(f"Starting Streamlit frontend on port {port}...")
        # Use relative path to avoid extension issues on Windows
        streamlit_path = "frontend/app.py"
        cmd = [
            sys.executable, "-m", "streamlit", "run", streamlit_path,
            "--server.port", str(port),
            "--server.address", "127.0.0.1",
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false"
        ]
        self.frontend_process = subprocess.Popen(
            cmd, 
            cwd=self.base_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        # Start a thread to log errors from the frontend
        import threading
        def log_stderr():
            for line in self.frontend_process.stderr:
                logger.error(f"Frontend Error: {line.strip()}")
        threading.Thread(target=log_stderr, daemon=True).start()

    def run_all(self, api_port: int = 8000, frontend_port: int = 8501):
        self.setup_directories()
        self.initialize_models()
        logger.info("=" * 50)
        logger.info("EatSafe AI Application Starting...")
        logger.info("=" * 50)
        logger.info(f"API: http://localhost:{api_port}")
        logger.info(f"Frontend: http://localhost:{frontend_port}")
        logger.info("=" * 50)

        self._run_api_server(api_port)
        self._run_frontend_server(frontend_port)

        try:
            while True:
                if self.api_process and self.api_process.poll() is not None:
                    logger.error("API process terminated unexpectedly.")
                    break
                if self.frontend_process and self.frontend_process.poll() is not None:
                    logger.error("Frontend process terminated unexpectedly.")
                    break
                import time
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("Shutting down...")
        finally:
            if self.api_process and self.api_process.poll() is None:
                self.api_process.terminate()
                self.api_process.wait()
            if self.frontend_process and self.frontend_process.poll() is None:
                self.frontend_process.terminate()
                self.frontend_process.wait()
            logger.info("Shutdown complete")


def main():
    parser = argparse.ArgumentParser(description="EatSafe AI - Food Health Analyzer")
    parser.add_argument('--mode', choices=['api', 'frontend', 'all'], default='all',
                       help='Run mode: api, frontend, or all')
    parser.add_argument('--api-port', type=int, default=8000, help='API server port')
    parser.add_argument('--frontend-port', type=int, default=8501, help='Frontend server port')
    parser.add_argument('--host', default='0.0.0.0', help='API host')
    parser.add_argument('--init-only', action='store_true',
                       help='Only initialize models without running servers')

    args = parser.parse_args()

    app = EatSafeApplication()

    if args.init_only:
        app.setup_directories()
        app.initialize_models()
        logger.info("Initialization complete!")
        return

    if args.mode == 'api':
        app.setup_directories()
        app.initialize_models()
        app._run_api_server(port=args.api_port)
    elif args.mode == 'frontend':
        app.setup_directories()
        app._run_frontend_server(port=args.frontend_port)
    else:
        app.run_all(api_port=args.api_port, frontend_port=args.frontend_port)


if __name__ == "__main__":
    main()
