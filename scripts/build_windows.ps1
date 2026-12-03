$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
# OpenCV's Windows CRT must receive this before Python starts.
$env:OPENCV_IO_ENABLE_OPENEXR = '1'
$Root = Split-Path $PSScriptRoot -Parent
$Dist = Join-Path $Root 'dist'
$Bundle = Join-Path $Dist 'CorridorKey-Windows-x64'
if (Test-Path $Bundle) { throw "Build destination already exists: $Bundle" }
New-Item -ItemType Directory -Force $Bundle | Out-Null
$Source = Join-Path $Bundle 'src'
New-Item -ItemType Directory $Source | Out-Null
$Archive = Join-Path $Dist 'source.tar'
git -C $Root archive --format=tar -o $Archive HEAD
tar -xf $Archive -C $Source
Remove-Item $Archive
# uv's standalone Python remains relocatable; a venv would retain runner paths.
$env:UV_PYTHON_INSTALL_DIR = Join-Path $env:RUNNER_TEMP 'ck-python'
uv python install 3.12
$Managed = (& uv python find --managed-python 3.12).Trim()
$PythonDir = Split-Path $Managed -Parent
Copy-Item $PythonDir (Join-Path $Bundle 'Python') -Recurse
$Python = Join-Path $Bundle 'Python/python.exe'
uv pip install --python $Python --system --break-system-packages 'torch==2.9.1' 'torchvision==0.24.1' --index-url https://download.pytorch.org/whl/cu128
uv pip install --python $Python --system --break-system-packages -r "$Source/requirements.txt" -r "$Source/requirements-gui.txt"
& $Python "$Source/scripts/build_opendrt.py"
New-Item -ItemType Directory -Force "$Bundle/packaging/windows" | Out-Null
Copy-Item "$Source/packaging/windows/launch.py" "$Bundle/packaging/windows/launch.py"
# FFmpeg is supplied by the CI step (and must include both executable tools).
New-Item -ItemType Directory "$Bundle/tools" | Out-Null
foreach ($Name in @('ffmpeg', 'ffprobe')) {
    Copy-Item (Get-Command "$Name.exe").Source "$Bundle/tools/$Name.exe"
}
Copy-Item "$Source/packaging/windows/README.txt" "$Bundle/README.txt"
Copy-Item "$Source/third_party/opendrt/LICENSE" "$Bundle/tools/COPYING.GPLv3"
Copy-Item "$Source/packaging/windows/FFmpeg-NOTICE.txt" "$Bundle/tools/FFmpeg-NOTICE.txt"
& "$Bundle/tools/ffmpeg.exe" -version | Out-File -Encoding utf8 "$Bundle/tools/FFmpeg-build.txt"
& "$Bundle/tools/ffmpeg.exe" -L 2>&1 | Out-File -Encoding utf8 "$Bundle/tools/FFmpeg-license.txt"
git -C $Root rev-parse HEAD | Set-Content -Encoding ascii "$Bundle/SOURCE_COMMIT.txt"
uv pip freeze --python $Python | Out-File -Encoding utf8 "$Bundle/DEPENDENCIES.txt"
@'
@echo off
set OPENCV_IO_ENABLE_OPENEXR=1
start "" "%~dp0Python\pythonw.exe" "%~dp0packaging\windows\launch.py" %*
'@ | Set-Content -Encoding ascii "$Bundle/CorridorKey.cmd"
& $Python "$Bundle/packaging/windows/launch.py" --self-test
if ($LASTEXITCODE -ne 0) { throw 'Windows self-test failed' }
# Store large already-compressed binaries quickly; upload-artifact compresses.
& 7z a -tzip -mx=1 "$Dist/CorridorKey-Windows-x64.zip" "$Bundle"
if ($LASTEXITCODE -ne 0) { throw 'Archiving failed' }

$Hash = (Get-FileHash "$Dist/CorridorKey-Windows-x64.zip" -Algorithm SHA256).Hash.ToLower()
"$Hash  CorridorKey-Windows-x64.zip" | Set-Content -Encoding ascii "$Dist/CorridorKey-Windows-x64.zip.sha256"
