"""The library of ``compushady.html``: ``pip install compushady[html]`` installs it.

``lib`` holds compushady's native library built with HTML pages. ``import compushady`` loads it
in place of its own when both packages have the same version; there is nothing to use here."""
import os

lib_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib")
