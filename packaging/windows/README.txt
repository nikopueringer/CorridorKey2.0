CorridorKey community Windows x64 build

Extract the complete ZIP to a writable folder and run CorridorKey.cmd.
Requires Windows 10/11 x64 and an NVIDIA GPU supported by CUDA 12.8 with
an up-to-date driver. A standalone Python runtime, CUDA-enabled PyTorch,
FFmpeg/FFprobe and OpenDRT are included. No system Python is required.

The first launch offers a download of approximately 5 GB of model files.
Models are stored in %LOCALAPPDATA%\CorridorKey\models and reused across
app updates; allow at least 12 GB free for installation. Launcher logs:
%LOCALAPPDATA%\CorridorKey\logs\launcher.log.

This package contains the desktop video renderer. The Resolve OFX plugin
and its live single-frame preview are currently Linux/macOS components.
The Windows CI smoke test checks startup, queue, tools and OpenDRT on CPU;
it does not certify performance on a Windows NVIDIA GPU.

Source and third-party licenses are in src/LICENSE, src/THIRD_PARTY_NOTICES.md,
and src/third_party. Model downloads retain their publishers' licenses.
