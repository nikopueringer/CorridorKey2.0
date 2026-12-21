#!/usr/bin/env python3
import argparse
import json
import os
import shlex
import sys
import subprocess
import tempfile
import shutil
from pathlib import Path

from corridorkey_respill import launcher as respill_launcher

DEFAULT_TEMP_DIR = str(Path(tempfile.gettempdir()) / "corridorkey_v2")

class Colors:
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    BOLD = "\033[1m"
    RESET = "\033[0m"

def print_header(title):
    print(f"\n{Colors.BOLD}{Colors.GREEN}=== {title} ==={Colors.RESET}")

def print_subheader(title):
    print(f"\n{Colors.BOLD}{Colors.CYAN}--- {title} ---{Colors.RESET}")

def clean_path(path_str):
    path_str = path_str.strip()
    # Remove surrounding single/double quotes added by drag-and-drop
    if (path_str.startswith('"') and path_str.endswith('"')) or (path_str.startswith("'") and path_str.endswith("'")):
        path_str = path_str[1:-1]
    # Replace escaped spaces
    if os.name != "nt":
        path_str = path_str.replace("\\ ", " ")
    path_str = os.path.expanduser(path_str)
    return os.path.abspath(path_str)

def load_path_mappings():
    """Optional Windows-to-Linux path prefix map for remote/shared-storage setups.

    Reads `path_mappings.json` next to this script (or the file named by
    CORRIDORKEY_PATH_MAPPINGS), e.g. {"S:\\": "/mnt/storage"}. No file means
    no translation.
    """
    map_file = Path(os.environ.get(
        "CORRIDORKEY_PATH_MAPPINGS", Path(__file__).resolve().parent / "path_mappings.json"))
    if not map_file.is_file():
        return {}
    with open(map_file) as f:
        return json.load(f)

def translate_windows_path(path_str):
    if os.name == "nt":
        return path_str

    cleaned = path_str.strip()
    if (cleaned.startswith('"') and cleaned.endswith('"')) or (cleaned.startswith("'") and cleaned.endswith("'")):
        cleaned = cleaned[1:-1]
        
    mappings = load_path_mappings()

    for win_prefix, linux_prefix in mappings.items():
        if cleaned.lower().startswith(win_prefix.lower()):
            rel_path = cleaned[len(win_prefix):]
            linux_path = os.path.join(linux_prefix, rel_path).replace("\\", "/")
            linux_path = "/" + linux_path.lstrip("/")
            return linux_path
            
    if cleaned.startswith("\\\\"):
        return cleaned.replace("\\", "/")
        
    return path_str

def find_alpha_hint(input_path):
    input_path = Path(input_path)
    parent_dir = input_path.parent
    base_name = input_path.stem
    
    # Common video and image extensions
    allowed_extensions = {'.mp4', '.mov', '.avi', '.mkv', '.webm', '.png', '.jpg', '.jpeg', '.exr'}
    
    hint_files = []
    if parent_dir.exists():
        for item in parent_dir.iterdir():
            if item.is_file() and item.suffix.lower() in allowed_extensions:
                name_lower = item.name.lower()
                prefix_lower = f"{base_name.lower()}_alphahint"
                if name_lower.startswith(prefix_lower):
                    hint_files.append(item)
                    
    return hint_files[0] if hint_files else None

def find_first_frame_hint(input_path):
    """Locate a companion first-frame hint image next to the input.

    Preferred convention is the input name with "FrameHint" appended
    (case-insensitive, optional _ - or space separator), e.g. shot01.mov ->
    shot01FrameHint.png. The older "_alphahint" naming is still accepted as a
    fallback.
    """
    input_path = Path(input_path)
    parent_dir = input_path.parent
    base_name = input_path.stem.lower()

    # Common image extensions
    allowed_extensions = {'.png', '.jpg', '.jpeg', '.exr'}

    frame_hints = []
    legacy_hints = []
    if parent_dir.exists():
        for item in sorted(parent_dir.iterdir()):
            if item.is_file() and item.suffix.lower() in allowed_extensions:
                name_lower = item.stem.lower()
                if not name_lower.startswith(base_name):
                    continue
                remainder = name_lower[len(base_name):].lstrip("_- ")
                if remainder.startswith("framehint"):
                    frame_hints.append(item)
                elif remainder.startswith("alphahint"):
                    legacy_hints.append(item)

    hint_files = frame_hints or legacy_hints
    return hint_files[0] if hint_files else None

def resolve_image_seq_dirs(dir_path):
    dir_path = Path(dir_path)
    if not dir_path.is_dir():
        return None, None
    input_dir = None
    alphahint_dir = None
    try:
        for item in dir_path.iterdir():
            if item.is_dir():
                name_lower = item.name.lower()
                if name_lower == "input":
                    input_dir = item
                elif name_lower == "alphahint":
                    alphahint_dir = item
    except Exception:
        pass
    return input_dir, alphahint_dir

def check_image_sequence_dir(dir_path):
    input_dir, alphahint_dir = resolve_image_seq_dirs(dir_path)
    if input_dir:
        image_extensions = {'.png', '.jpg', '.jpeg', '.exr', '.tiff', '.tif', '.webp'}  # (DPX cannot be read)
        try:
            for file in input_dir.iterdir():
                if file.is_file() and file.suffix.lower() in image_extensions:
                    return input_dir, alphahint_dir
        except Exception:
            pass
    return None, None

def get_batch_clips(dir_path):
    dir_path = Path(dir_path)
    video_extensions = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}
    
    clips = []
    try:
        # Find video files and valid image sequence folders directly in the directory
        for item in sorted(dir_path.iterdir()):
            if item.is_file() and item.suffix.lower() in video_extensions:
                if "_alphahint" not in item.name.lower():
                    clips.append(item)
            elif item.is_dir():
                seq_input_dir, _ = check_image_sequence_dir(item)
                if seq_input_dir:
                    clips.append(item)
    except Exception as e:
        print(f"{Colors.YELLOW}[WARNING] Error scanning directory: {e}{Colors.RESET}")
        
    return clips

def prompt_choices(title, options, default=1):
    print(f"\n{Colors.BOLD}{Colors.BLUE}{title}{Colors.RESET}")
    for idx, opt in enumerate(options, 1):
        suffix = " (Default)" if idx == default else ""
        print(f"  {idx}) {opt}{suffix}")
    while True:
        try:
            choice = input(f"Select choice [1-{len(options)}]: ").strip()
            if not choice:
                return default
            val = int(choice)
            if 1 <= val <= len(options):
                return val
        except ValueError:
            pass
        print(f"Invalid selection. Please choose a number between 1 and {len(options)}.")

def prompt_confirm(prompt_str, default=True):
    suffix = " [Y/n]" if default else " [y/N]"
    val = input(f"\n{Colors.BOLD}{Colors.BLUE}{prompt_str}{Colors.RESET}{suffix}: ").strip().lower()
    if not val:
        return default
    return val.startswith('y')

def prompt_input(prompt_str, default=None, validator=None):
    suffix = f" (Default: {default})" if default is not None else ""
    while True:
        val = input(f"\n{Colors.BOLD}{Colors.BLUE}{prompt_str}{Colors.RESET}{suffix}: ").strip()
        if not val:
            if default is not None:
                return default
            print("This setting is required.")
            continue
        if validator:
            try:
                cleaned = validator(val)
                if cleaned is not None:
                    return cleaned
            except Exception:
                pass
            print(f"{Colors.YELLOW}Invalid input value.{Colors.RESET}")
            continue
        return val

def prompt_hann_window():
    window_choice = prompt_choices(
        "Select Hann Window Presets (Temporal Context):",
        [
            "High VRAM (48 chunk, 24 stride) - Recommended for standard GPUs",
            "Medium VRAM (24 chunk, 12 stride) - Lower peak memory",
            "Low VRAM (8 chunk, 4 stride) - Minimal memory, fast startup",
            "Max Continuity (80 chunk, 40 stride) - Requires high workstation VRAM",
            "Custom Size"
        ],
        default=1
    )
    presets = {1: (48, 24), 2: (24, 12), 3: (8, 4), 4: (80, 40)}
    if window_choice in presets:
        return presets[window_choice]
    hann_chunk = int(prompt_input("Enter Hann Chunk (integer):", default="48"))
    hann_stride = int(prompt_input("Enter Hann Stride (integer):", default="24"))
    return hann_chunk, hann_stride

def format_command(cmd, windows=None):
    """corridorkey_respill: the command quoted for this system's shell, so it can be copied and run."""
    if not (os.name == "nt" if windows is None else windows):
        return shlex.join(cmd)
    return " ".join(_windows_arg(str(a)) for a in cmd)

def _windows_arg(arg):
    """One argument for cmd.exe: quoted (by the C runtime's rules, as subprocess.list2cmdline does) when it has a
    space, a quote or a character cmd would act on (& | < > ^ ( )); unchanged otherwise."""
    if arg and not any(c in arg for c in ' \t"&|<>^()'):
        return arg
    out, backslashes = ['"'], 0
    for c in arg:
        if c == "\\":
            backslashes += 1
            continue
        out.append("\\" * (backslashes * 2 + 1) + c if c == '"' else "\\" * backslashes + c)
        backslashes = 0
    out.append("\\" * (backslashes * 2) + '"')
    return "".join(out)

def run_recolor(runs):
    """corridorkey_respill: run recolor.py once per clip (its argument lists from respill_launcher.ask_recolor)."""
    package_root = Path(__file__).resolve().parent
    cmds = [[sys.executable, str(package_root / "recolor.py"), *args] for args in runs]
    print_header("New Colours From Saved Parts")
    for cmd in cmds:
        print(f"{Colors.BOLD}{Colors.YELLOW}{format_command(cmd)}{Colors.RESET}\n")
    if not prompt_confirm(f"Do you want to run {'this command' if len(cmds) == 1 else 'these commands'} now?",
                          default=True):
        print("Canceled.")
        return
    for cmd in cmds:
        out_dir = cmd[cmd.index("--output_dir") + 1]
        try:
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in process.stdout:
                print(line, end="")
            process.wait()
            if process.returncode == 0:
                print(f"\n{Colors.BOLD}{Colors.GREEN}[SUCCESS] New colours written to: {out_dir}{Colors.RESET}\n")
            else:
                print(f"\n{Colors.BOLD}{Colors.YELLOW}[ERROR] recolor.py failed with exit code "
                      f"{process.returncode}{Colors.RESET}\n")
        except KeyboardInterrupt:
            print(f"\n{Colors.YELLOW}[INTERRUPTED] Canceled by user.{Colors.RESET}\n")
            break

def main():
    if os.name == "nt":
        os.system("")  # enables ANSI colors in the Windows console
    print_header("CorridorKey v2 Interactive Runner (despill / respill fork)")
    
    # 1. Resolve Input Path
    input_path_str = ""
    if len(sys.argv) > 1:
        input_path_str = sys.argv[1]
        print(f"Input path passed via argument: {input_path_str}")
    else:
        input_path_str = input(f"{Colors.BOLD}{Colors.BLUE}Drag and drop your video file or directory here and press Enter:{Colors.RESET}\n").strip()
    
    input_path = clean_path(translate_windows_path(input_path_str))
    if not os.path.exists(input_path):
        print(f"{Colors.YELLOW}[ERROR] Input path does not exist: {input_path}{Colors.RESET}")
        sys.exit(1)
        
    print(f"Resolved input path: {Colors.GREEN}{input_path}{Colors.RESET}")

    ui = respill_launcher.UI(prompt_choices, prompt_confirm, prompt_input, print_subheader)
    # corridorkey_respill: parts saved by an earlier run (--save_parts) give new colours without the network
    seq_dir = check_image_sequence_dir(input_path)[0]
    clips = get_batch_clips(input_path) if os.path.isdir(input_path) and not seq_dir else [Path(input_path)]
    recolor_runs = respill_launcher.ask_recolor(ui, input_path, clips)
    if recolor_runs is not None:
        run_recolor(recolor_runs)
        sys.exit(0)
    if os.path.isdir(input_path) and not seq_dir and not clips:  # (said before the model questions, not after)
        print(f"{Colors.YELLOW}[ERROR] Directory contains no supported video clips or frame subdirectories: {input_path}{Colors.RESET}")
        sys.exit(1)

    # corridorkey_respill: model, fit and respill colours first (they decide which hint options exist)
    choice = respill_launcher.ask_model(ui)
    
    is_image_seq_dir = False
    seq_input_dir = None
    seq_hint_dir = None
    seq_input_dir, seq_hint_dir = check_image_sequence_dir(input_path)
    if seq_input_dir:
        is_image_seq_dir = True
        
    is_batch = os.path.isdir(input_path) and not is_image_seq_dir
    
    if is_batch:
        # ======================================================================
        # BATCH DIRECTORY MODE
        # ======================================================================
        batch_clips = get_batch_clips(input_path)
        if not batch_clips:
            print(f"{Colors.YELLOW}[ERROR] Directory contains no supported video clips or frame subdirectories: {input_path}{Colors.RESET}")
            sys.exit(1)
            
        print(f"Found {Colors.GREEN}{len(batch_clips)}{Colors.RESET} clips to process in batch.")
        
        # Analyze if any clips have companion hints
        any_have_hints = False
        has_video_hint = False
        for clip in batch_clips:
            if clip.is_dir():
                _, seq_hint_dir = resolve_image_seq_dirs(clip)
                if seq_hint_dir:
                    any_have_hints = True
                    has_video_hint = True
            else:
                hint = find_alpha_hint(clip)
                if hint:
                    any_have_hints = True
                    if hint.suffix.lower() in {'.mp4', '.mov', '.avi', '.mkv', '.webm'}:
                        has_video_hint = True
                    
        # Config options (Hint variables apply only to clips with hints)
        hint_quality = 0.75
        no_carry_hint = False
        carry_hint_quality = 0.95
        
        matte_edit_args = []
        if any_have_hints:
            print_subheader("Hint Configuration for Batch Clips")
            # corridorkey_respill: None = the model's default trust for each hint kind
            hint_quality = respill_launcher.ask_quality(ui, choice, "clips with AlphaHints")
            matte_edit_args = respill_launcher.ask_matte_edits(ui)

        if any_have_hints and not choice.gf:
            if has_video_hint:
                is_authoritative = prompt_confirm("Should video hints be authoritative on every frame (disabling predicted carry)?", default=False)
                no_carry_hint = is_authoritative
                
            if not no_carry_hint:
                carry_hint_quality = prompt_input(
                    "Enter carry hint quality value [0.0 - 1.0] (trust level for predicted hints)",
                    default="0.95",
                    validator=lambda v: float(v) if 0.0 <= float(v) <= 1.0 else None
                )

        # corridorkey_respill: clips without a hint file - GreenFormer always keys them automatically
        def _keyed(c):  # no matte for this clip (for GreenFormer also: only a first-frame image)
            h = resolve_image_seq_dirs(c)[1] if c.is_dir() else find_alpha_hint(c)
            return h is None or (choice.gf and not c.is_dir()
                                 and h.suffix.lower() not in {'.mp4', '.mov', '.avi', '.mkv', '.webm'})
        any_keyed = any(_keyed(c) for c in batch_clips)
        no_hint_key = choice.gf
        if not choice.gf and any_keyed:
            no_hint_key = prompt_choices(
                "For clips without an AlphaHint:",
                ["No hint (the model picks the subject)",
                 "Automatic key (an HSV key of the plate on every frame)"], default=1) == 2
        key_screen = respill_launcher.ask_screen(ui) if (no_hint_key and any_keyed) else "auto"
        key_quality = (respill_launcher.ask_quality(ui, choice, "the automatic key")
                       if (no_hint_key and any_keyed) else None)
        no_hint_label = "Automatic Key" if no_hint_key else "No Hint"

        # Output configurations
        output_choice = input(f"\n{Colors.BOLD}{Colors.BLUE}The default setting exports all four outputs: alpha, fg, cutout, and checker. To customize, enter any numbers separated by space or press Enter to keep all outputs:{Colors.RESET}\n"
                              "  1) alpha (predicted matte preview) [Default]\n"
                              "  2) fg (predicted foreground RGB preview) [Default]\n"
                              "  3) cutout (ProRes 4444 QuickTime with alpha and despill) [Default]\n"
                              "  4) checker (checkerboard composite with despill preview) [Default]\n"
                              "Selection: ").strip()
        
        outputs = []
        if not output_choice:
            outputs = ["alpha", "fg", "cutout", "checker"]
        else:
            mapping = {1: "alpha", 2: "fg", 3: "cutout", 4: "checker"}
            parts = output_choice.replace(",", " ").split()
            for p in parts:
                try:
                    num = int(p)
                    if num in mapping:
                        outputs.append(mapping[num])
                except ValueError:
                    pass
            if not outputs:
                outputs = ["alpha", "fg", "cutout", "checker"]
        outputs = respill_launcher.fix_outputs(choice, outputs)  # corridorkey_respill
        print(f"Selected outputs: {Colors.GREEN}{', '.join(outputs)}{Colors.RESET}")
        format_args = respill_launcher.ask_output_format(ui)  # corridorkey_respill: video or EXR

        cutout_linear = False
        if "cutout" in outputs and not format_args:  # (EXR cutouts are always scene-linear)
            print_subheader("Cutout Color Space & Alpha Mode")
            cutout_choice = prompt_choices(
                "Select Cutout Color Space & Alpha Mode:",
                [
                    "Straight sRGB color with linear alpha (Default / Standard compatibility)",
                    "Straight linear color with linear alpha (VFX linear)"
                ],
                default=1
            )
            cutout_linear = (cutout_choice == 2)

        despill_strength = 0.5
        if ("cutout" in outputs or "checker" in outputs) and not choice.fork:  # the fork's models are despilled
            print_subheader("Despill Configuration")
            val = prompt_input(
                "Enter despill strength [0.0 - 1.0] (0.0 is no despill, 1.0 is full despill)",
                default="0.5",
                validator=lambda v: float(v) if 0.0 <= float(v) <= 1.0 else None
            )
            despill_strength = float(val)

        # Incoming Image Color Space Configuration
        frame_dir_linear = True
        has_image_seq = any(clip.is_dir() for clip in batch_clips)
        if has_image_seq:
            print_subheader("Incoming Image Color Space")
            gamma_choice = prompt_choices(
                "Select incoming image color space / input gamma:",
                [
                    "Linear gamma (Default for linear EXR sequence)",
                    "sRGB input gamma (default for PNG sequences)"
                ],
                default=1
            )
            frame_dir_linear = (gamma_choice == 1)

        # VRAM profile (corridorkey_respill: GreenFormer runs frame by frame and has none)
        vram_choice = 1 if choice.gf else prompt_choices(
            "Select GPU Memory Profile:",
            [
                "Auto - detect free GPU memory and pick the best settings that fit each clip",
                "Manual - choose Low VRAM mode and Hann window size yourself"
            ],
            default=1
        )
        auto_vram = (vram_choice == 1)
        low_vram = False
        hann_chunk = 48
        hann_stride = 24
        temp_dir = DEFAULT_TEMP_DIR
        if not auto_vram:
            low_vram = prompt_confirm("Enable Low VRAM mode? (Recommended for 4K video or consumer GPUs)", default=False)
            hann_chunk, hann_stride = prompt_hann_window()
        if low_vram:
            custom_temp = prompt_confirm("Use a custom directory for feature caching? (Useful if the system temp folder has limited space)", default=False)
            if custom_temp:
                temp_dir = clean_path(prompt_input("Enter cache directory path:"))

        # Advanced options
        customize_advanced = prompt_confirm("Customize advanced settings (output folder name, frame limits)?", default=False)
        
        output_dir_str = ""
        num_frames = -1
        start_mode = "begin"
        
        if customize_advanced:
            output_dir_str = prompt_input("Enter custom output directory path (leave empty to use default folder):", default="")
                
            limit_choice = prompt_input("Enter frame limit (number of frames, or 'all')", default="all")
            if limit_choice.lower() != "all":
                try:
                    num_frames = int(limit_choice)
                    start_mode_choice = prompt_choices(
                        "Select Start Mode for partial clips:",
                        [
                            "Start from the beginning (begin)",
                            "Take a centered segment (middle)",
                            "Take a deterministic random segment (random_middle)"
                        ],
                        default=1
                    )
                    start_modes = ["begin", "middle", "random_middle"]
                    start_mode = start_modes[start_mode_choice - 1]
                except ValueError:
                    print(f"{Colors.YELLOW}Invalid frame limit choice, using 'all'.{Colors.RESET}")
                    num_frames = -1

        custom_output_parent = None
        if output_dir_str:
            custom_output_parent = clean_path(translate_windows_path(output_dir_str))

        # Print Batch Execution Plan
        print_header(f"Batch Execution Plan ({len(batch_clips)} clips)")
        for idx, clip in enumerate(batch_clips, 1):
            if clip.is_dir():
                _, seq_hint_dir = resolve_image_seq_dirs(clip)
                hint_str = f"using {seq_hint_dir.name}" if seq_hint_dir else no_hint_label
                print(f"  {idx}) {Colors.CYAN}{clip.name}{Colors.RESET} (Image Sequence) -> running in {Colors.GREEN}{hint_str}{Colors.RESET} mode")
            else:
                hint = find_alpha_hint(clip)
                if hint:
                    hint_type = "Full Hint Video" if hint.suffix.lower() in {'.mp4', '.mov', '.avi', '.mkv', '.webm'} else "First-Frame Hint"
                    print(f"  {idx}) {Colors.CYAN}{clip.name}{Colors.RESET} -> running in {Colors.GREEN}{hint_type}{Colors.RESET} mode (using {hint.name})")
                else:
                    print(f"  {idx}) {Colors.CYAN}{clip.name}{Colors.RESET} -> running in {Colors.YELLOW}{no_hint_label}{Colors.RESET} mode")

        confirm_batch = prompt_confirm(f"Do you want to run this batch of {len(batch_clips)} clips now?", default=True)
        if not confirm_batch:
            print("Batch execution canceled.")
            sys.exit(0)

        # Run Batch Sequentially
        package_root = Path(__file__).resolve().parent
        for idx, clip in enumerate(batch_clips, 1):
            print_header(f"Processing Clip {idx} of {len(batch_clips)}: {clip.name}")
            
            # Resolve actual input path and hint path
            clip_hint_video_path = None
            clip_hint_first_frame = None
            clip_inference_mode = 1
            
            if clip.is_dir():
                seq_input_dir, seq_hint_dir = resolve_image_seq_dirs(clip)
                clip_input_to_pass = str(seq_input_dir)
                if seq_hint_dir:
                    clip_hint_video_path = str(seq_hint_dir)
                    clip_inference_mode = 3
                    print(f"Applying companion AlphaHint image sequence: {Colors.CYAN}{seq_hint_dir.name}{Colors.RESET}")
                else:
                    print(f"Running image sequence in {no_hint_label} mode.")
            else:
                clip_input_to_pass = str(clip)
                hint = find_alpha_hint(clip)
                if hint:
                    if hint.suffix.lower() in {'.mp4', '.mov', '.avi', '.mkv', '.webm'}:
                        clip_hint_video_path = str(hint)
                        clip_inference_mode = 3
                        print(f"Applying companion AlphaHint video: {Colors.CYAN}{hint.name}{Colors.RESET}")
                    else:
                        clip_hint_first_frame = str(hint)
                        clip_inference_mode = 2
                        print(f"Applying companion First-Frame Hint image: {Colors.CYAN}{hint.name}{Colors.RESET}")
                else:
                    print(f"Running clip in {Colors.YELLOW}{no_hint_label}{Colors.RESET} mode.")

            # Resolve output directory
            if custom_output_parent:
                output_dir = str(Path(custom_output_parent) / f"out_{clip.stem}").replace("\\", "/")
            else:
                output_dir = str(clip.parent / f"out_{clip.stem}").replace("\\", "/")
            print(f"Output directory: {Colors.GREEN}{output_dir}{Colors.RESET}")

            # Assemble command
            cmd = [sys.executable, str(package_root / "infer.py")]
            cmd.extend(["--input", clip_input_to_pass])
            cmd.extend(["--output_dir", output_dir])
            cmd.extend(choice.model_args())  # corridorkey_respill

            if clip_hint_first_frame and choice.gf:
                print(f"{Colors.YELLOW}GreenFormer cannot use a first-frame hint: keying this clip automatically "
                      f"instead.{Colors.RESET}")
                clip_hint_first_frame, clip_inference_mode = None, 1
            if clip_hint_first_frame:
                cmd.extend(["--hint_first_frame", clip_hint_first_frame])
            if clip_hint_video_path:
                cmd.extend(["--hint_video", clip_hint_video_path])
                
            if clip_inference_mode in (2, 3) and (clip_hint_first_frame or clip_hint_video_path):
                cmd.extend(matte_edit_args)
                if hint_quality is not None:
                    cmd.extend(["--hint_quality", str(hint_quality)])
                if choice.gf:
                    pass
                elif no_carry_hint:
                    cmd.append("--no_carry_hint")
                else:
                    cmd.extend(["--carry_hint_quality", str(carry_hint_quality)])
            elif no_hint_key:
                cmd.extend(["--hint", "key", "--screen", key_screen])
                if key_quality is not None:
                    cmd.extend(["--hint_quality", str(key_quality)])
                    
            cmd.extend(["--outputs"] + outputs)
            cmd.extend(format_args)
            if cutout_linear:
                cmd.append("--cutout_linear")
            if not choice.fork:
                cmd.extend(["--despill_strength", str(despill_strength)])
            if clip.is_dir() and frame_dir_linear:
                cmd.append("--frame_dir_linear")
            
            if low_vram:
                cmd.append("--low_vram")
                cmd.extend(["--temp_dir", temp_dir])

            # With no memory flags, infer.py picks them from free GPU memory.
            if not auto_vram:
                cmd.extend(["--hann_chunk", str(hann_chunk)])
                cmd.extend(["--hann_stride", str(hann_stride)])
            
            if num_frames > 0:
                cmd.extend(["--num_frames", str(num_frames)])
                cmd.extend(["--start_mode", start_mode])

            print(f"Running command: {format_command(cmd)}\n")
            print("Starting up (loading PyTorch)...")  # corridorkey_respill
            try:
                # Pre-set offline mode variables
                env = os.environ.copy()
                env["HF_HUB_OFFLINE"] = "1"
                env["TRANSFORMERS_OFFLINE"] = "1"
                
                process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
                for line in process.stdout:
                    print(line, end="")
                process.wait()
                
                if process.returncode == 0:
                    print(f"\n{Colors.BOLD}{Colors.GREEN}[SUCCESS] Finished {clip.name} successfully!{Colors.RESET}")
                else:
                    print(f"\n{Colors.BOLD}{Colors.YELLOW}[ERROR] Failed {clip.name} with exit code {process.returncode}{Colors.RESET}")
            except KeyboardInterrupt:
                print(f"\n{Colors.YELLOW}[INTERRUPTED] Batch paused by user.{Colors.RESET}")
                confirm_continue = prompt_confirm("Do you want to continue to the next clip in the batch?", default=True)
                if not confirm_continue:
                    print("Batch execution aborted.")
                    break
        print_header("Batch Directory Processing Complete")
        sys.exit(0)

    else:
        # ======================================================================
        # SINGLE CLIP MODE (with loop capability)
        # ======================================================================
        # 2. Check for Alpha Hint file in the same directory (first run)
        hint_video_path = None
        hint_first_frame = None
        inference_mode = 1 # 1: No Hint, 2: First-Frame, 3: Full Hint Video
        
        if is_image_seq_dir:
            if seq_hint_dir:
                print(f"\n{Colors.YELLOW}>>> Found matching AlphaHint directory: {seq_hint_dir.name}{Colors.RESET}")
                use_discovered = prompt_confirm(f"Would you like to use this directory as the Full Hint Video?", default=True)
                if use_discovered:
                    hint_video_path = str(seq_hint_dir)
                    inference_mode = 3
                    print(f"Selected mode: {Colors.GREEN}Full Hint Video (using auto-discovered directory){Colors.RESET}")
        else:
            discovered_hint = find_alpha_hint(input_path)
            # corridorkey_respill: a single image is a first-frame matte, as in batch mode, not a hint video
            hint_is_image = (discovered_hint is not None
                             and discovered_hint.suffix.lower() not in {'.mp4', '.mov', '.avi', '.mkv', '.webm'})
            if hint_is_image and choice.gf:
                print(f"\n{Colors.YELLOW}>>> Found {discovered_hint.name}, a single image: GreenFormer needs a matte "
                      f"for every frame, so it is not used.{Colors.RESET}")
            elif hint_is_image:
                print(f"\n{Colors.YELLOW}>>> Found matching AlphaHint image: {discovered_hint.name}{Colors.RESET}")
                if prompt_confirm("Would you like to use this image as the First-Frame Hint?", default=True):
                    hint_first_frame = str(discovered_hint)
                    inference_mode = 2
                    print(f"Selected mode: {Colors.GREEN}First-Frame Hint (using auto-discovered image){Colors.RESET}")
            elif discovered_hint:
                print(f"\n{Colors.YELLOW}>>> Found matching AlphaHint file: {discovered_hint.name}{Colors.RESET}")
                use_discovered = prompt_confirm(f"Would you like to use this file as the Full Hint Video?", default=True)
                if use_discovered:
                    hint_video_path = str(discovered_hint)
                    inference_mode = 3
                    print(f"Selected mode: {Colors.GREEN}Full Hint Video (using auto-discovered file){Colors.RESET}")
                
        # 3. Prompt for Inference Mode if not already selected via auto-hint
        if inference_mode == 1 and not hint_video_path:
            # corridorkey_respill: 4 = automatic key; GreenFormer needs a hint on every frame
            modes = ([4, 3] if choice.gf else [1, 4, 2, 3])
            labels = {1: "No Hint (Model automatically selects the foreground subject)",
                      4: "Automatic Key (an HSV key of the plate on every frame)",
                      2: "First-Frame Hint (Provide starting matte image/directory)",
                      3: "Full Hint Video (Provide a matte/roto video/directory for every frame)"}
            mode_choice = prompt_choices(
                "Choose Inference Mode:",
                [labels[m] for m in modes],
                default=1
            )
            inference_mode = modes[mode_choice - 1]
            
            if inference_mode == 2:
                discovered_first_frame = find_first_frame_hint(input_path)
                if discovered_first_frame:
                    hint_first_frame = str(discovered_first_frame)
                    print(f"{Colors.YELLOW}>>> Found matching First-Frame Hint: {discovered_first_frame.name}{Colors.RESET}")
                else:
                    print(f"{Colors.YELLOW}[WARNING] No companion '{Path(input_path).stem}FrameHint' image found next to the input.{Colors.RESET}")
                    hint_first_frame_str = prompt_input("Enter path to first-frame hint image/matte:")
                    hint_first_frame = clean_path(translate_windows_path(hint_first_frame_str))
                    if not os.path.exists(hint_first_frame):
                        print(f"{Colors.YELLOW}[ERROR] First frame hint path does not exist: {hint_first_frame}{Colors.RESET}")
                        sys.exit(1)
            elif inference_mode == 3:
                hint_video_str = prompt_input("Enter path to full hint video or directory:")
                hint_video_path = clean_path(translate_windows_path(hint_video_str))
                if not os.path.exists(hint_video_path):
                    print(f"{Colors.YELLOW}[ERROR] Hint video path does not exist: {hint_video_path}{Colors.RESET}")
                    sys.exit(1)

        # 4. Prompt for carry-hint details
        no_carry_hint = False
        hint_quality = None  # corridorkey_respill: None = the model's default trust for this hint
        carry_hint_quality = 0.95
        matte_edit_args = []
        key_screen = "auto"

        if inference_mode == 4:
            key_screen = respill_launcher.ask_screen(ui)
            hint_quality = respill_launcher.ask_quality(ui, choice, "the automatic key")
        if inference_mode in (2, 3):
            matte_edit_args = respill_launcher.ask_matte_edits(ui)
        if inference_mode in (2, 3) and not choice.gf:
            # Ask for hint quality
            hint_quality = respill_launcher.ask_quality(ui, choice, "your matte")
                
            if inference_mode == 3:
                # Full hint video has carry options
                is_authoritative = prompt_confirm("Should the hint video be authoritative on every frame (disabling predicted carry hints)?", default=False)
                no_carry_hint = is_authoritative
                
            if not no_carry_hint:
                carry_q = prompt_input(
                    "Enter carry hint quality value [0.0 - 1.0] (trust level for predicted hints)",
                    default="0.95",
                    validator=lambda v: float(v) if 0.0 <= float(v) <= 1.0 else None
                )
                carry_hint_quality = carry_q

        # 5. Output configurations
        output_choice = input(f"\n{Colors.BOLD}{Colors.BLUE}The default setting exports all four outputs: alpha, fg, cutout, and checker. To customize, enter any numbers separated by space or press Enter to keep all outputs:{Colors.RESET}\n"
                              "  1) alpha (predicted matte preview) [Default]\n"
                              "  2) fg (predicted foreground RGB preview) [Default]\n"
                              "  3) cutout (ProRes 4444 QuickTime with alpha and despill) [Default]\n"
                              "  4) checker (checkerboard composite with despill preview) [Default]\n"
                              "Selection: ").strip()
        
        outputs = []
        if not output_choice:
            outputs = ["alpha", "fg", "cutout", "checker"]
        else:
            mapping = {1: "alpha", 2: "fg", 3: "cutout", 4: "checker"}
            parts = output_choice.replace(",", " ").split()
            for p in parts:
                try:
                    num = int(p)
                    if num in mapping:
                        outputs.append(mapping[num])
                except ValueError:
                    pass
            if not outputs:
                outputs = ["alpha", "fg", "cutout", "checker"]
        outputs = respill_launcher.fix_outputs(choice, outputs)  # corridorkey_respill
        print(f"Selected outputs: {Colors.GREEN}{', '.join(outputs)}{Colors.RESET}")
        format_args = respill_launcher.ask_output_format(ui)  # corridorkey_respill: video or EXR

        cutout_linear = False
        if "cutout" in outputs and not format_args:  # (EXR cutouts are always scene-linear)
            cutout_choice = prompt_choices(
                "Select Cutout Color Space & Alpha Mode:",
                [
                    "Straight sRGB color with linear alpha (Default / Standard compatibility)",
                    "Straight linear color with linear alpha (VFX linear)"
                ],
                default=1
            )
            cutout_linear = (cutout_choice == 2)

        despill_strength = 0.5
        if ("cutout" in outputs or "checker" in outputs) and not choice.fork:  # the fork's models are despilled
            print_subheader("Despill Configuration")
            val = prompt_input(
                "Enter despill strength [0.0 - 1.0] (0.0 is no despill, 1.0 is full despill)",
                default="0.5",
                validator=lambda v: float(v) if 0.0 <= float(v) <= 1.0 else None
            )
            despill_strength = float(val)

        # Incoming Image Color Space Configuration
        frame_dir_linear = True
        if is_image_seq_dir:
            print_subheader("Incoming Image Color Space")
            gamma_choice = prompt_choices(
                "Select incoming image color space / input gamma:",
                [
                    "Linear gamma (Default for linear EXR sequence)",
                    "sRGB input gamma (default for PNG sequences)"
                ],
                default=1
            )
            frame_dir_linear = (gamma_choice == 1)

        # 6. VRAM profile (corridorkey_respill: GreenFormer runs frame by frame and has none)
        vram_choice = 1 if choice.gf else prompt_choices(
            "Select GPU Memory Profile:",
            [
                "Auto - detect free GPU memory and pick the best settings that fit each clip",
                "Manual - choose Low VRAM mode and Hann window size yourself"
            ],
            default=1
        )
        auto_vram = (vram_choice == 1)
        low_vram = False
        hann_chunk = 48
        hann_stride = 24
        temp_dir = DEFAULT_TEMP_DIR
        if not auto_vram:
            low_vram = prompt_confirm("Enable Low VRAM mode? (Recommended for 4K video or consumer GPUs)", default=False)
            hann_chunk, hann_stride = prompt_hann_window()
        if low_vram:
            custom_temp = prompt_confirm("Use a custom directory for feature caching? (Useful if the system temp folder has limited space)", default=False)
            if custom_temp:
                temp_dir = clean_path(prompt_input("Enter cache directory path:"))

        # 7. Advanced options
        customize_advanced = prompt_confirm("Customize advanced settings (output folder name, frame limits)?", default=False)
        
        output_dir_str = ""
        num_frames = -1
        start_mode = "begin"
        
        if customize_advanced:
            # Output directory
            output_dir_str = prompt_input("Enter custom output directory path (leave empty to use default folder):", default="")
                
            # Frame limits
            limit_choice = prompt_input("Enter frame limit (number of frames, or 'all')", default="all")
            if limit_choice.lower() != "all":
                try:
                    num_frames = int(limit_choice)
                    start_mode_choice = prompt_choices(
                        "Select Start Mode for partial clips:",
                        [
                            "Start from the beginning (begin)",
                            "Take a centered segment (middle)",
                            "Take a deterministic random segment (random_middle)"
                        ],
                        default=1
                    )
                    start_modes = ["begin", "middle", "random_middle"]
                    start_mode = start_modes[start_mode_choice - 1]
                except ValueError:
                    print(f"{Colors.YELLOW}Invalid frame limit choice, using 'all'.{Colors.RESET}")
                    num_frames = -1

        # Keep track of custom output directory parent to maintain clean batch routing
        custom_output_parent = None
        if output_dir_str:
            custom_output_parent = clean_path(translate_windows_path(output_dir_str))

        is_first_run = True

        # Execution Loop for Single Clip Mode
        while True:
            if not is_first_run:
                print_header("Process Another Video")
                next_input_str = input(f"{Colors.BOLD}{Colors.BLUE}Drag and drop another video file here to process with the same settings (or press Enter to exit):{Colors.RESET}\n").strip()
                if not next_input_str:
                    print("\nExiting interactive runner. Goodbye!")
                    break
                    
                input_path = clean_path(translate_windows_path(next_input_str))
                if not os.path.exists(input_path):
                    print(f"{Colors.YELLOW}[ERROR] Input path does not exist: {input_path}{Colors.RESET}\n")
                    continue
                    
                print(f"Resolved input path: {Colors.GREEN}{input_path}{Colors.RESET}")
                
                is_image_seq_dir = False
                seq_input_dir = None
                seq_hint_dir = None
                seq_input_dir, seq_hint_dir = check_image_sequence_dir(input_path)
                if seq_input_dir:
                    is_image_seq_dir = True
                
                # Resolve hints for the new video
                hint_video_path = None
                hint_first_frame = None
                
                if inference_mode == 2:
                    if is_image_seq_dir:
                        print(f"{Colors.YELLOW}[WARNING] First-frame hint mode is not supported for directory image sequence structures. Skipping first-frame hint.{Colors.RESET}")
                    else:
                        # Try to auto-discover first-frame hint in new folder
                        discovered = find_first_frame_hint(input_path)
                        if discovered:
                            print(f"{Colors.YELLOW}>>> Found matching First-Frame Hint: {discovered.name}{Colors.RESET}")
                            hint_first_frame = str(discovered)
                        else:
                            hint_str = input(f"\n{Colors.BOLD}{Colors.BLUE}Enter path to first-frame hint image/matte for this video (or press Enter to skip hint):{Colors.RESET}\n").strip()
                            if hint_str:
                                hint_first_frame = clean_path(translate_windows_path(hint_str))
                                if not os.path.exists(hint_first_frame):
                                    print(f"{Colors.YELLOW}[ERROR] Hint path does not exist. Running this clip without hints.{Colors.RESET}")
                                    hint_first_frame = None
                                
                elif inference_mode == 3:
                    if is_image_seq_dir:
                        if seq_hint_dir:
                            print(f"{Colors.YELLOW}>>> Found matching AlphaHint directory: {seq_hint_dir.name}{Colors.RESET}")
                            hint_video_path = str(seq_hint_dir)
                    else:
                        # Try to auto-discover full hint video in new folder
                        discovered = find_alpha_hint(input_path)
                        if discovered and discovered.suffix.lower() not in {'.mp4', '.mov', '.avi', '.mkv', '.webm'}:
                            print(f"{Colors.YELLOW}>>> {discovered.name} is a single image, not a hint for every "
                                  f"frame: not used.{Colors.RESET}")  # corridorkey_respill
                            discovered = None
                        if discovered:
                            print(f"{Colors.YELLOW}>>> Found matching AlphaHint file: {discovered.name}{Colors.RESET}")
                            hint_video_path = str(discovered)
                        else:
                            hint_str = input(f"\n{Colors.BOLD}{Colors.BLUE}Enter path to full hint video/directory for this video (or press Enter to skip hint):{Colors.RESET}\n").strip()
                            if hint_str:
                                hint_video_path = clean_path(translate_windows_path(hint_str))
                                if not os.path.exists(hint_video_path):
                                    print(f"{Colors.YELLOW}[ERROR] Hint path does not exist. Running this clip without hints.{Colors.RESET}")
                                    hint_video_path = None

            is_first_run = False

            # Determine output directory for the current clip
            if custom_output_parent:
                input_path_obj = Path(input_path)
                output_dir = str(Path(custom_output_parent) / f"out_{input_path_obj.stem}").replace("\\", "/")
            else:
                input_path_obj = Path(input_path)
                output_dir = str(input_path_obj.parent / f"out_{input_path_obj.stem}").replace("\\", "/")
                
            print(f"Output directory: {Colors.GREEN}{output_dir}{Colors.RESET}")

            # Assemble inference command
            package_root = Path(__file__).resolve().parent
            cmd = [sys.executable, str(package_root / "infer.py")]
            
            input_path_to_pass = str(seq_input_dir) if is_image_seq_dir else input_path
            cmd.extend(["--input", input_path_to_pass])
            cmd.extend(["--output_dir", output_dir])
            cmd.extend(choice.model_args())  # corridorkey_respill
            
            if hint_first_frame:
                cmd.extend(["--hint_first_frame", hint_first_frame])
            if hint_video_path:
                cmd.extend(["--hint_video", hint_video_path])
                
            if inference_mode in (2, 3) and (hint_first_frame or hint_video_path):
                cmd.extend(matte_edit_args)
                if hint_quality is not None:
                    cmd.extend(["--hint_quality", str(hint_quality)])
                if choice.gf:
                    pass
                elif no_carry_hint:
                    cmd.append("--no_carry_hint")
                else:
                    cmd.extend(["--carry_hint_quality", str(carry_hint_quality)])
            elif inference_mode == 4:
                cmd.extend(["--hint", "key", "--screen", key_screen])
                if hint_quality is not None:
                    cmd.extend(["--hint_quality", str(hint_quality)])
                    
            cmd.extend(["--outputs"] + outputs)
            cmd.extend(format_args)
            if cutout_linear:
                cmd.append("--cutout_linear")
            if not choice.fork:
                cmd.extend(["--despill_strength", str(despill_strength)])
            if is_image_seq_dir and frame_dir_linear:
                cmd.append("--frame_dir_linear")
            
            if low_vram:
                cmd.append("--low_vram")
                cmd.extend(["--temp_dir", temp_dir])

            # With no memory flags, infer.py picks them from free GPU memory.
            if not auto_vram:
                cmd.extend(["--hann_chunk", str(hann_chunk)])
                cmd.extend(["--hann_stride", str(hann_stride)])
            
            if num_frames > 0:
                cmd.extend(["--num_frames", str(num_frames)])
                cmd.extend(["--start_mode", start_mode])

            # Execute
            print_header("Executing Inference Command")
            print(f"Command:\n{Colors.BOLD}{Colors.YELLOW}{format_command(cmd)}{Colors.RESET}\n")
            
            confirm_run = prompt_confirm("Do you want to run this command now?", default=True)
            if not confirm_run:
                print("Skipping this video.\n")
                continue
            print("Starting up (loading PyTorch)...")  # corridorkey_respill
            try:
                # Pre-set offline mode variables
                env = os.environ.copy()
                env["HF_HUB_OFFLINE"] = "1"
                env["TRANSFORMERS_OFFLINE"] = "1"
                
                process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
                for line in process.stdout:
                    print(line, end="")
                process.wait()
                
                if process.returncode == 0:
                    print(f"\n{Colors.BOLD}{Colors.GREEN}[SUCCESS] CorridorKey v2 inference completed successfully!{Colors.RESET}")
                    print(f"Outputs written to: {Colors.CYAN}{output_dir}{Colors.RESET}\n")
                else:
                    print(f"\n{Colors.BOLD}{Colors.YELLOW}[ERROR] Inference failed with exit code {process.returncode}{Colors.RESET}\n")
            except KeyboardInterrupt:
                print(f"\n{Colors.YELLOW}[INTERRUPTED] Inference run canceled by user.{Colors.RESET}\n")

if __name__ == "__main__":
    main()
