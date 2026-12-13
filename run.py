"""Последовательное выполнение в новом ядре."""
import os
from pathlib import Path
import sys
import nbformat
from nbclient import NotebookClient

quick = '--quick' in sys.argv
cache = Path('.cache').resolve()
cache.mkdir(exist_ok=True)
for key in ('MPLCONFIGDIR','IPYTHONDIR','JUPYTER_RUNTIME_DIR'):
    os.environ[key] = str(cache/key)
path = Path('semantic_search.ipynb')
book = nbformat.read(path, as_version=4)
if quick:
    for cell in book.cells:
        cell.source = cell.source.replace('QUICK = False','QUICK = True')
    path = cache/'quick.ipynb'
NotebookClient(book,timeout=1800,kernel_name='python3').execute()
nbformat.write(book,path)
