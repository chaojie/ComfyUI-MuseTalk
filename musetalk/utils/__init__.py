import sys
from os.path import abspath, dirname
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
current_dir = dirname(abspath(__file__))
parent_dir = dirname(current_dir)
sys.path.append(parent_dir+'/utils')
