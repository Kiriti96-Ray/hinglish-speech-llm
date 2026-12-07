"""Interactive comparison of two speech recognizers on one short Hinglish clip."""

import json
import sys
from pathlib import Path

import spaces
import gradio as gr
import soundfile as sf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str((ROOT if (ROOT / "src").exists() else ROOT.parent) / "src"))
from switch_hyper_ultravox.comparison import load_switchhyper, load_whisper
from switch_hyper_ultravox.data import resample_audio_to_16k
from switch_hyper_ultravox.runtime import resolve_device

device = resolve_device()
switchhyper = load_switchhyper(device)
whisper = load_whisper(device)


@spaces.GPU(duration=45)
def compare(path):
    if not path:
        raise gr.Error("Choose an example, record a clip, or upload audio.")
    info = sf.info(path)
    if not 0.5 <= info.duration <= 12:
        raise gr.Error("Choose a clip between 0.5 and 12 seconds.")
    waveform, rate = sf.read(path, dtype="float32")
    audio = resample_audio_to_16k(waveform, rate)
    return switchhyper(audio), whisper(audio)


with gr.Blocks(title="Hinglish transcription comparison") as demo:
    gr.Markdown("# Hinglish transcription comparison\nRecord or upload 0.5–12 seconds of Hindi–English speech to compare both transcripts.")
    clip = gr.Audio(sources=["upload", "microphone"], type="filepath", format="wav", label="Hinglish audio")
    manifest = ROOT / "examples" / "clips.json"
    if manifest.exists():
        ref = gr.Textbox(label="Dataset reference for the selected example", interactive=False)
        clip.input(lambda: "", outputs=ref)
        examples = [[str(manifest.parent / row["file"]), row["reference"]]
                    for row in json.loads(manifest.read_text())]
        gr.Examples(examples, inputs=[clip, ref], cache_examples=False)
    run = gr.Button("Transcribe with both models", variant="primary")
    with gr.Row():
        ours = gr.Textbox(label="SwitchHyper", interactive=False)
        baseline = gr.Textbox(label="Whisper large-v3-turbo", interactive=False)
    run.click(compare, inputs=clip, outputs=[ours, baseline], api_name="compare", concurrency_limit=1)
    with gr.Accordion("Benchmark on 112 clips", open=False):
        gr.Markdown((ROOT / "comparison.md").read_text())
    gr.Markdown("[Model card](https://huggingface.co/Kiriti-Ray/switchhyper-hinglish) · [Code and evaluation](https://github.com/Kiriti96-Ray/hinglish-speech-llm) · Examples from [MUCS-Hinglish](https://huggingface.co/datasets/dianavdavidson/MUCS-Hinglish), from the [MUCS 2021 corpus](https://www.openslr.org/104/), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).")

if __name__ == "__main__":
    demo.queue().launch(max_file_size="12mb")
