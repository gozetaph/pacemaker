#!/usr/bin/env python3
import os
import sys

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from pacemaker.train import main

if __name__ == "__main__":
    main()
