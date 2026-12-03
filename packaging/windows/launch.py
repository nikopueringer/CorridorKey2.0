"""Relocatable Windows entry point; models and logs stay outside the package."""
import os
from pathlib import Path
import sys

bundle = Path(__file__).resolve().parents[2]
source = bundle / 'src'
os.chdir(source)
sys.path.insert(0, str(source))
os.environ['PATH'] = str(bundle / 'tools') + os.pathsep + os.environ.get('PATH', '')
os.environ.setdefault('CORRIDORKEY_ASSET_ROOT', str(Path(os.environ['LOCALAPPDATA']) / 'CorridorKey' / 'models'))
os.environ['CORRIDORKEY_PYTHON'] = str(bundle / 'Python' / 'python.exe')
os.environ['CORRIDORKEY_BUNDLED_APP'] = '1'
if '--self-test' in sys.argv:
    import subprocess
    import tempfile
    import torch
    from PySide6.QtWidgets import QApplication
    from gui.main_window import MainWindow
    from corridorkey.display_mapping import map_scene_to_display
    import numpy as np
    assert sys.platform == 'win32'
    assert torch.version.cuda is not None, 'CUDA-enabled PyTorch required'
    for tool in ('ffmpeg', 'ffprobe'):
        subprocess.run([tool, '-version'], check=True, stdout=subprocess.DEVNULL)
    assert np.isfinite(map_scene_to_display(np.ones((4, 3), np.float32))).all()
    app = QApplication([])
    with tempfile.TemporaryDirectory() as temp:
        window = MainWindow(session_path=Path(temp) / 'queue.json')
        window.show(); app.processEvents(); window.close(); app.processEvents()
    subprocess.run([sys.executable, str(source / 'infer.py'), '--help'], check=True)
    print('Windows bundle self-test passed')
else:
    logs = Path(os.environ['LOCALAPPDATA']) / 'CorridorKey' / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    stream = (logs / 'launcher.log').open('a', encoding='utf-8', buffering=1)
    sys.stdout = sys.stderr = stream
    from gui.app import main
    raise SystemExit(main())
