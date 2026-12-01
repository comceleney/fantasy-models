import os
import sys

# Run from anywhere: the tests import cfbproj from the cfb folder and read fits/
# relative to it, the same as the weekly scripts do.
CFB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CFB)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(CFB)
