import argparse
from contextlib import contextmanager
import logging
import os
from pathlib import Path
import re
import sys
import tomllib
import warnings
import wave


os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import torch
from chatterbox.mtl_tts import ChatterboxMultilingualTTS


DEFAULT_CONFIG_PATH = Path("config.toml")
DEFAULT_LANGUAGE_ID = "es"
DEFAULT_DEVICE = "auto"
DEFAULT_EXAGGERATION = 0.5
DEFAULT_CFG_WEIGHT = 0.5
DEFAULT_TEMPERATURE = 0.8
DEFAULT_AUDIO_PROMPT_PATH = ""
DEFAULT_MAX_CHARS = 700
DEFAULT_INPUT_DIR = Path("files/in")
DEFAULT_OUTPUT_DIR = Path("files/out")
INPUT_SUFFIXES = {".txt", ".md"}
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?…])\s+")


class FilteredStdout:
    def __init__(self, wrapped, blocked_fragments: tuple[str, ...]):
        self.wrapped = wrapped
        self.blocked_fragments = blocked_fragments

    def write(self, text: str) -> int:
        if any(fragment in text for fragment in self.blocked_fragments) or text == "\n":
            return len(text)
        return self.wrapped.write(text)

    def flush(self) -> None:
        self.wrapped.flush()

    def isatty(self) -> bool:
        return self.wrapped.isatty()


@contextmanager
def suppress_library_stdout(*blocked_fragments: str):
    original_stdout = sys.stdout
    sys.stdout = FilteredStdout(original_stdout, blocked_fragments)
    try:
        yield
    finally:
        sys.stdout = original_stdout


def configure_library_noise() -> None:
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    logging.getLogger("transformers").setLevel(logging.ERROR)
    logging.getLogger("chatterbox.models.t3.inference.alignment_stream_analyzer").setLevel(
        logging.ERROR
    )
    warnings.filterwarnings("ignore", category=FutureWarning)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a WAV audio file from a .txt or .md file with Chatterbox."
    )
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        help=(
            "Input .txt/.md file or directory. Files become .wav next to the "
            "input by default. Directories convert all .txt/.md files inside."
        ),
    )
    parser.add_argument(
        "-i",
        "--input",
        dest="input_option",
        type=Path,
        help="Input .txt/.md file or directory. Same as positional input.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output .wav file. Only valid when input is a single file.",
    )
    parser.add_argument(
        "-l",
        "--language",
        "--language-id",
        dest="language",
        help="Chatterbox language id. Overrides config.toml.",
    )
    parser.add_argument(
        "-r",
        "--reference",
        "--audio-prompt",
        dest="reference",
        type=Path,
        help="Reference audio prompt WAV. Overrides config.toml.",
    )
    parser.add_argument(
        "-e",
        "--expression",
        "--exaggeration",
        dest="expression",
        type=float,
        help="Emotion/expression amount. Overrides config.toml.",
    )
    parser.add_argument(
        "-g",
        "--guidance",
        "--cfg-weight",
        dest="guidance",
        type=float,
        help="CFG weight. Overrides config.toml.",
    )
    parser.add_argument(
        "-t",
        "--temperature",
        type=float,
        help="Sampling temperature. Overrides config.toml.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        help="Maximum text characters per Chatterbox generation chunk.",
    )
    return parser.parse_args()


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict:
    config = {
        "language_id": DEFAULT_LANGUAGE_ID,
        "device": DEFAULT_DEVICE,
        "exaggeration": DEFAULT_EXAGGERATION,
        "cfg_weight": DEFAULT_CFG_WEIGHT,
        "temperature": DEFAULT_TEMPERATURE,
        "audio_prompt_path": DEFAULT_AUDIO_PROMPT_PATH,
        "max_chars": DEFAULT_MAX_CHARS,
        "input_dir": DEFAULT_INPUT_DIR,
        "output_dir": DEFAULT_OUTPUT_DIR,
    }

    if not config_path.is_file():
        return config

    with config_path.open("rb") as config_file:
        parsed = tomllib.load(config_file)

    chatterbox_config = parsed.get("chatterbox", {})
    paths_config = parsed.get("paths", {})

    config["language_id"] = chatterbox_config.get("language_id", config["language_id"])
    config["device"] = chatterbox_config.get("device", config["device"])
    config["exaggeration"] = float(
        chatterbox_config.get("exaggeration", config["exaggeration"])
    )
    config["cfg_weight"] = float(chatterbox_config.get("cfg_weight", config["cfg_weight"]))
    config["temperature"] = float(
        chatterbox_config.get("temperature", config["temperature"])
    )
    config["audio_prompt_path"] = chatterbox_config.get(
        "audio_prompt_path", config["audio_prompt_path"]
    )
    config["max_chars"] = int(chatterbox_config.get("max_chars", config["max_chars"]))
    config["input_dir"] = Path(paths_config.get("input_dir", config["input_dir"]))
    config["output_dir"] = Path(paths_config.get("output_dir", config["output_dir"]))

    return config


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def patch_torch_load_for_mps(device: str) -> None:
    if device != "mps":
        return

    original_torch_load = torch.load
    map_location = torch.device(device)

    def patched_torch_load(*args, **kwargs):
        if "map_location" not in kwargs:
            kwargs["map_location"] = map_location
        return original_torch_load(*args, **kwargs)

    torch.load = patched_torch_load


def load_model(device: str) -> ChatterboxMultilingualTTS:
    print(f"Loading Chatterbox Multilingual on {device}")
    with suppress_library_stdout("loaded PerthNet"):
        return ChatterboxMultilingualTTS.from_pretrained(device=device)


def validate_paths(input_path: Path, output_path: Path) -> bool:
    if not input_path.is_file():
        print(f"Skipping {input_path}: input file does not exist")
        return False

    if input_path.suffix.lower() not in INPUT_SUFFIXES:
        print(f"Skipping {input_path}: input file must be .txt or .md")
        return False

    if output_path.suffix.lower() != ".wav":
        print(f"Skipping {input_path}: output file must be .wav")
        return False

    return True


def default_output_path(input_path: Path, output_dir: Path | None = None) -> Path:
    parent = output_dir if output_dir is not None else input_path.parent
    return parent / f"{input_path.stem}.wav"


def audio_prompt_or_none(audio_prompt_path: Path | None) -> str | None:
    if audio_prompt_path is None:
        return None
    if not str(audio_prompt_path):
        return None
    if not audio_prompt_path.is_file():
        print(f"Warning: audio prompt not found, ignoring: {audio_prompt_path}")
        return None
    return str(audio_prompt_path)


def split_long_text(text: str, max_chars: int) -> list[str]:
    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n+", text)]
    chunks = []
    current = ""

    for paragraph in paragraphs:
        if not paragraph:
            continue

        for sentence in SENTENCE_BOUNDARY_RE.split(paragraph):
            sentence = sentence.strip()
            if not sentence:
                continue

            if len(sentence) > max_chars:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(split_oversized_text(sentence, max_chars))
                continue

            next_chunk = f"{current} {sentence}".strip() if current else sentence
            if len(next_chunk) <= max_chars:
                current = next_chunk
            else:
                chunks.append(current)
                current = sentence

        if current:
            chunks.append(current)
            current = ""

    if current:
        chunks.append(current)

    return chunks


def split_oversized_text(text: str, max_chars: int) -> list[str]:
    chunks = []
    current = ""
    for word in text.split():
        next_chunk = f"{current} {word}".strip() if current else word
        if len(next_chunk) <= max_chars:
            current = next_chunk
        else:
            if current:
                chunks.append(current)
            current = word
    if current:
        chunks.append(current)
    return chunks


def write_wav_chunk(output_file: wave.Wave_write, wav: torch.Tensor) -> int:
    samples = wav.detach().cpu().squeeze().clamp(-1, 1)
    pcm = (samples.numpy() * 32767).astype("int16")
    output_file.writeframes(pcm.tobytes())
    return int(samples.numel())


def convert_file(
    model: ChatterboxMultilingualTTS,
    input_path: Path,
    output_path: Path,
    language_id: str,
    audio_prompt_path: Path | None,
    exaggeration: float,
    cfg_weight: float,
    temperature: float,
    max_chars: int,
) -> bool:
    if not validate_paths(input_path, output_path):
        return False

    print(f"Processing {input_path}")
    text = input_path.read_text(encoding="utf-8").strip()
    if not text:
        print(f"Skipping {input_path}: input file is empty")
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    chunks = split_long_text(text, max_chars=max_chars)
    prompt_path = audio_prompt_or_none(audio_prompt_path)

    print(f"Text chunks: {len(chunks)}")
    chunks_written = 0
    frames_written = 0
    with wave.open(str(output_path), "wb") as output_file:
        output_file.setnchannels(1)
        output_file.setsampwidth(2)
        output_file.setframerate(model.sr)

        for index, chunk in enumerate(chunks, start=1):
            print(f"Generating chunk {index}/{len(chunks)}")
            wav = model.generate(
                chunk,
                language_id=language_id,
                audio_prompt_path=prompt_path,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
                temperature=temperature,
            )
            frames_written += write_wav_chunk(output_file, wav)
            chunks_written += 1

    if chunks_written == 0:
        print(f"Skipping {input_path}: no audio was generated")
        return False

    seconds = frames_written / model.sr
    print(f"Generated {output_path} ({chunks_written} chunks, {seconds:.1f}s)")
    return True


def find_batch_inputs(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        return []

    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in INPUT_SUFFIXES
    )


def convert_many(
    model: ChatterboxMultilingualTTS,
    input_paths: list[Path],
    language_id: str,
    audio_prompt_path: Path | None,
    exaggeration: float,
    cfg_weight: float,
    temperature: float,
    max_chars: int,
    output_dir: Path | None = None,
) -> int:
    if not input_paths:
        print("No .txt or .md files found")
        return 1

    success_count = 0
    for input_path in input_paths:
        output_path = default_output_path(input_path, output_dir=output_dir)
        if convert_file(
            model=model,
            input_path=input_path,
            output_path=output_path,
            language_id=language_id,
            audio_prompt_path=audio_prompt_path,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            temperature=temperature,
            max_chars=max_chars,
        ):
            success_count += 1

    print(f"Converted {success_count}/{len(input_paths)} files")
    return 0 if success_count > 0 else 1


def main() -> int:
    configure_library_noise()
    args = parse_args()
    config = load_config()

    if args.input is not None and args.input_option is not None:
        print("Input can be provided either positionally or with -i/--input, not both.")
        return 1

    input_path = args.input_option or args.input
    language_id = args.language or config["language_id"]
    audio_prompt_path = (
        args.reference
        if args.reference is not None
        else Path(config["audio_prompt_path"])
        if config["audio_prompt_path"]
        else None
    )
    exaggeration = (
        args.expression if args.expression is not None else config["exaggeration"]
    )
    cfg_weight = args.guidance if args.guidance is not None else config["cfg_weight"]
    temperature = (
        args.temperature if args.temperature is not None else config["temperature"]
    )
    max_chars = args.max_chars if args.max_chars is not None else config["max_chars"]

    if input_path is None and args.output is not None:
        print("Output file cannot be used in default batch mode. Pass an input file too.")
        return 1

    device = resolve_device(config["device"])
    patch_torch_load_for_mps(device)

    if input_path is None:
        input_dir = config["input_dir"]
        output_dir = config["output_dir"]
        input_paths = find_batch_inputs(input_dir)
        if not input_paths:
            print(f"No .txt or .md files found in {input_dir}/")
            return 1
        model = load_model(device)
        return convert_many(
            model=model,
            input_paths=input_paths,
            language_id=language_id,
            audio_prompt_path=audio_prompt_path,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            temperature=temperature,
            max_chars=max_chars,
            output_dir=output_dir,
        )

    if input_path.is_dir():
        if args.output is not None:
            print("Output file cannot be used when input is a directory.")
            return 1

        input_paths = find_batch_inputs(input_path)
        if not input_paths:
            print(f"No .txt or .md files found in {input_path}/")
            return 1
        model = load_model(device)
        return convert_many(
            model=model,
            input_paths=input_paths,
            language_id=language_id,
            audio_prompt_path=audio_prompt_path,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            temperature=temperature,
            max_chars=max_chars,
        )

    output_path = args.output or default_output_path(input_path)
    if not validate_paths(input_path, output_path):
        return 1

    model = load_model(device)
    success = convert_file(
        model=model,
        input_path=input_path,
        output_path=output_path,
        language_id=language_id,
        audio_prompt_path=audio_prompt_path,
        exaggeration=exaggeration,
        cfg_weight=cfg_weight,
        temperature=temperature,
        max_chars=max_chars,
    )
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
