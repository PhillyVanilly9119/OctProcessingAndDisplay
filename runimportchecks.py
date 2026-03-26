"""Get's called in the beginning to check if all packages are indeen installen (in venv)
"""


print("[INFO:] Running sanity checks on your machine to see if all packages are installed...")

import os
import sys
import cv2
import numpy as np
from tqdm import tqdm
from scipy import signal
from natsort import natsort
import matplotlib.pyplot as plt

