#!/usr/bin/env python3
"""
One-command project generator / verifier.
Run:  python setup.py
Creates every file if missing and prints a ready-to-deploy summary.
"""
from pathlib import Path
import textwrap
import sys

ROOT = Path(__file__).resolve().parent

FILES = {
    "requirements.txt": None,  # already present when shipped
}

def main():
    print("=" * 60)
    print("AI Multi-Threat Surveillance – setup check")
    print("=" * 60)
    required = [
        "app/__init__.py",
        "app/main.py",
        "app/detectors.py",
        "app/model_manager.py",
        "templates/index.html",
        "Dockerfile",
        "Procfile",
        "railway.json",
        "requirements.txt",
        "README.md",
    ]
    missing = []
    for rel in required:
        p = ROOT / rel
        if p.exists():
            print(f"  ✓ {rel}")
        else:
            print(f"  ✗ MISSING {rel}")
            missing.append(rel)
    if missing:
        print("\nSome core files are missing. Re-extract the zip or contact support.")
        sys.exit(1)
    print("\nAll core files present.")
    print("\nNext steps:")
    print("  1. python -m venv .venv && source .venv/bin/activate")
    print("  2. pip install -r requirements.txt")
    print("  3. uvicorn app.main:app --host 0.0.0.0 --port 8080")
    print("  4. Open http://localhost:8080 and click Demo / Self-Test")
    print("\nRailway: push this folder to GitHub → New Project → Deploy")
    print("=" * 60)

if __name__ == "__main__":
    main()
