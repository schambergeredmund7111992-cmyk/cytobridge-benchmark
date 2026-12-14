from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).with_name("render_publication_figures.py")),run_name="__main__")
