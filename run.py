"""DocuMind-AI Application Launcher."""
import subprocess
import sys
import uvicorn
from multiprocessing import Process
from app.config import settings


def start_api():
    """Start the FastAPI backend server."""
    uvicorn.run(
        "app.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.ENVIRONMENT.casefold() == "development",
        workers=settings.API_WORKERS,
    )


def start_ui():
    """Start the Streamlit frontend."""
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", "app/ui/Home.py",
         "--server.port", "8501"],
        check=True,
    )


if __name__ == "__main__":
    api_process = Process(target=start_api)
    ui_process = Process(target=start_ui)

    api_process.start()
    ui_process.start()

    try:
        api_process.join()
        ui_process.join()
    except KeyboardInterrupt:
        api_process.terminate()
        ui_process.terminate()
        print("\nShutdown complete.")
