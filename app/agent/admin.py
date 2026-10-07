"""Is this process running with administrator rights? Agent mode refuses to run if so (T-10)."""

import ctypes
import os
import sys


def is_elevated() -> bool:
    if sys.platform == "win32":
        try:
            return bool(ctypes.windll.shell32.IsUserAnAdmin())
        except (AttributeError, OSError):
            return True  # cannot tell: assume the worst
    return os.geteuid() == 0
