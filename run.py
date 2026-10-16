"""DocuMind-AI Application Launcher."""
import subprocess
import sys
import uvicorn
from multiprocessing import Process


def start_api():
    """Start the FastAPI backend server."""
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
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
