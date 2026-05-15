# util-readaloud-chatterbox

Small Python CLI that reads `.txt` and `.md` files and generates `.wav` audio
with Chatterbox Multilingual.

## Setup

```bash
pyenv install 3.11
pyenv local 3.11
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Run

Batch mode:

```bash
readaloud
```

This reads `.txt` and `.md` files from `files/in/` and writes `.wav` files to
`files/out/`.

Single file:

```bash
readaloud notes.txt
```

Folder:

```bash
readaloud path/to/folder
```

Explicit output:

```bash
readaloud notes.txt -o notes.wav
```

You can also pass input with `-i`:

```bash
readaloud -i notes.txt -o notes.wav
```

## Config

Defaults live in `config.toml`.

```toml
[chatterbox]
language_id = "es"
device = "auto"
exaggeration = 0.5
cfg_weight = 0.5
temperature = 0.8
audio_prompt_path = ""
max_chars = 700
```

To use a reference voice, place a WAV file under `files/ref/` and set:

```toml
[chatterbox]
audio_prompt_path = "files/ref/my-reference.wav"
```

If `audio_prompt_path` is empty, Chatterbox generates without a reference clip.

Useful generation options:

```text
-l, --language     Language id. Default: es
-r, --reference    Reference audio prompt WAV
-e, --expression   Expressiveness/emotional intensity. Default: 0.5
-g, --guidance     Classifier-free guidance strength. Default: 0.5
-t, --temperature  Sampling randomness. Default: 0.8
--max-chars        Maximum characters per generation chunk. Default: 700
```

Higher `temperature` can make speech less deterministic, but may also increase
instability or artifacts.

The underlying Chatterbox option names are still accepted as aliases:
`--language-id`, `--audio-prompt`, `--exaggeration`, and `--cfg-weight`.

Long texts are split into smaller chunks before generation to avoid Chatterbox
running out of memory on very large inputs.

If a long text still fails or sounds odd at chunk boundaries, try lowering
`max_chars`:

```bash
readaloud long.txt --max-chars 500
```

## Tempo

Chatterbox can speak fast. Use the optional FFmpeg helper to slow audio down
without changing pitch:

```bash
scripts/voice_tempo.sh input.wav output.wav
```

Default tempo is `0.85`, about 15% slower.
