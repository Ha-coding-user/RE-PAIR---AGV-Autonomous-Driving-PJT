"""Repository entry point. No arguments runs a motor-free simulation."""
from pathlib import Path
import sys

# Keep the standalone Jetson scripts and spawned watchdog on the same import path.
sys.path.insert(0, str(Path(__file__).resolve().parent / "jetank"))


def main():
    if len(sys.argv) == 1:
        from simulation import demo
        return demo()
    from autonomous_app import main as run_pipeline
    return run_pipeline()


if __name__ == "__main__":
    raise SystemExit(main())
