# AudioMap: Cloze-and-Choice Reinforcement Learning for Time-Aware Dense Audio Captioning

[![Project Page](https://img.shields.io/badge/%F0%9F%8C%90%20Project%20Page-AudioMap--Captioner-1B2838)](https://ryysayhi.github.io/AudioMap/)
[![Paper](https://img.shields.io/badge/arXiv-2608.09559-b31b1b)](https://arxiv.org/pdf/2608.09559)
[![GitHub](https://img.shields.io/badge/GitHub-AudioMap-181717?logo=github&logoColor=white)](https://github.com/ryysayhi/AudioMap)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-blue)](https://huggingface.co/KlingTeam/AudioMap)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-AudioMapCap--50K-green)](https://huggingface.co/KlingTeam/AudioMap/blob/main/AudioMapCap_50k_captioning.jsonl)


## 📢 News

- **[2026-12]** We released [AudioMap-7B](https://huggingface.co/KlingTeam/AudioMap/tree/main/Audiomap-7B), [AudioMap-3B](https://huggingface.co/KlingTeam/AudioMap/tree/main/Audiomap-3B), and [AudioMapCap-50K](https://huggingface.co/KlingTeam/AudioMap/blob/main/AudioMapCap_50k_captioning.jsonl) on Hugging Face.
- **[2026-12]** AudioMap has been accepted to AAAI 2027.
- **[2026-08]** We posted the [AudioMap preprint](https://arxiv.org/abs/2608.09559) on arXiv.


## ✨ Abstract

Time-aware dense audio captioning (TDAC) aims to generate multiple fine-grained attributes (dense) of the audio with precise time boundaries (time-aware). Existing methods struggle to achieve these two goals and mainly rely on supervised fine-tuning, yielding sub-optimal performance. While reinforcement learning (RL) shows promise, applying it to TDAC faces two main challenges: (1) existing rewards are too coarse to supervise multi-event, multi-attribute, and multi-relation descriptions in a fine-grained manner; and (2) temporal supervision is difficult for free-form captions, where flexible event-time expressions make reliable event-time correspondence challenging. To address these challenges, we propose AudioMap, a novel RL-based TDAC framework, which shifts to a unified cloze-and-choice reward paradigm. Specifically, we introduce the Evidence Sufficiency Reward (ESR) with an asymmetric hierarchical scoring mechanism to promote fine-grained accuracy and descriptive richness across diverse acoustic dimensions. Furthermore, we design the Event-Conditioned Temporal Reward (ECTR) to structurally bind timestamps to event semantics via temporal IoU, accompanied by a dual-curriculum learning strategy to facilitate the training process. Finally, to support this task, we construct the first time-aware fine-grained audio captioning dataset, AudioMapCap-44K, which contains 44K carefully annotated captions. Extensive experiments across diverse benchmarks show that AudioMap achieves state-of-the-art (SOTA) performance among open-source models and delivers competitive or superior results relative to proprietary models.

## 🌟 Method

<p align="center">
  <img src="docs/assets/framework.png" width="98%"/>
</p>

<p align="center"><strong>Overview of the AudioMap Framework.</strong></p>

## 🗂️ Dataset

We release **AudioMapCap-50K**, an expanded version of the AudioMapCap dataset introduced in our paper, on [Hugging Face](https://huggingface.co/KlingTeam/AudioMap/blob/main/AudioMapCap_50k_captioning.jsonl). It contains **49,924** fine-grained, timestamped captions covering 39,940 audio clips and 9,984 videos. The release includes annotations only, with media filenames, prompts, and captions.

### 📥 Download the Annotations

```bash
python -m pip install "huggingface_hub==0.36.2"
hf download KlingTeam/AudioMap AudioMapCap_50k_captioning.jsonl \
    --local-dir ./data
```

### 🔎 Dataset Preview

Each excerpt comes from `messages[1].content`. Row numbers start at 1.

| Example | Timestamped caption excerpts |
| :--- | :--- |
| **Speech and effects**<br>Video · 2,811 | `[00:15 - 00:18]` The male voice adds, "还护送小朋友回家。" (And escorted the child home).<br>`[00:15 - 00:16]` A rapid, high-pitched synthetic scuttling or running sound effect plays. |
| **Overlapping voices**<br>Audio · 44,005 | `[00:27 - 00:29]` The male speaker lowers his pitch sympathetically to say, "Oh, that poor kid."<br>`[00:28 - 00:30]` The female speaker overlaps him with a breathy, high-pitched, "Oh my goodness." |
| **Crowd and bell**<br>Audio · 4,975 | `[00:00 - 00:08]` The clip opens with ambient arena crowd murmuring.<br>`[00:02 - 00:04]` A resonant metallic ringside bell rings. |
| **Music transition**<br>Audio · 23,446 | `[00:57 - 01:03]` The bouncy game show music returns.<br>`[01:03 - 01:04]` The tape-rewind and static transition effect cuts it off. |
| **Successive sounds**<br>Audio · 18,288 | `[00:05 - 00:06]` The mechanical click of a car door opening is heard.<br>`[00:06 - 00:07]` A heavy thud of the door slamming shut occurs. |
| **Instantaneous cut**<br>Audio · 43,952 | `[00:48 - 00:48]` The speech, the underlying lo-fi beat, and the recording itself all cut off abruptly. |

## 🤗 Models

**AudioMap-7B** and **AudioMap-3B** generate time-aware dense captions from audio. Both models can also use video frames for context.

| Model | Size | Base model | Weights |
| :--- | :---: | :--- | :--- |
| AudioMap | **7B** | [Qwen2.5-Omni-7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B) | [🤗 AudioMap-7B](https://huggingface.co/KlingTeam/AudioMap/tree/main/Audiomap-7B) |
| AudioMap | **3B** | [Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B) | [🤗 AudioMap-3B](https://huggingface.co/KlingTeam/AudioMap/tree/main/Audiomap-3B) |

## 🚀 Quick Start

Both examples use vLLM on GPUs `0` and `1`. Start with a short clip of your own. You can run either example without downloading the AudioMapCap annotations.

### 1. 📥 Set Up the Environment and Download AudioMap-7B

The following setup targets Python 3.10 on x86-64 Linux (e.g., Ubuntu 22.04) with a compatible NVIDIA driver. In a fresh environment, install the inference dependencies and the Hugging Face CLI.

```bash
python -m pip install "vllm==0.19.0" "transformers==4.57.6" \
    "qwen-omni-utils[decord]==0.0.9" "huggingface_hub==0.36.2"
```

Download AudioMap-7B and run the examples from the same working directory.

```bash
hf download KlingTeam/AudioMap --include "Audiomap-7B/*" \
    --local-dir ./checkpoints
```

To use **AudioMap-3B**, replace `Audiomap-7B` with `Audiomap-3B` in the download command and in `MODEL_PATH` in either example.

### 2. 🎧 Caption a Single Audio Clip

Replace `example.wav` with your audio file. Save the following code as `caption_audio.py` and run `python caption_audio.py`.

```python
import os
from multiprocessing import set_start_method

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from qwen_omni_utils import process_mm_info
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

if __name__ == "__main__":
    set_start_method("spawn", force=True)

    MODEL_PATH = "./checkpoints/Audiomap-7B"
    audio_path = "example.wav"

    llm = LLM(
        model=MODEL_PATH,
        trust_remote_code=True,
        gpu_memory_utilization=0.85,
        tensor_parallel_size=2,
        limit_mm_per_prompt={"image": 0, "video": 1, "audio": 1},
        max_num_seqs=50,
        max_model_len=32768,
        seed=1234,
    )
    sampling_params = SamplingParams(
        temperature=0.6, top_p=0.95, top_k=20, max_tokens=2048
    )
    processor = AutoProcessor.from_pretrained(
        MODEL_PATH, trust_remote_code=True
    )

    prompt_text = (
        "Provide an exhaustive timestamped caption of this audio clip, leaving out no audible detail. "
        "Describe everything strictly based on the audio in chronological order. "
        "Use timestamp spans in the exact bracket format [MM:SS - MM:SS] before each principal audible event. "
        "For instantaneous events, using the same start and end time is acceptable, such as [00:15 - 00:15]. "
        "Use separate timestamp spans for distinct speech turns, music sections, sound effects, background changes, edits, or transitions. "
        "Overlapping timestamp spans are allowed when events truly overlap. "
        "Avoid tiny low-value micro-timestamps, but do not merge multiple meaningful events into one broad timestamp. "
        "When speech is present, provide the full transcription of all discernible spoken content rather than a summary or paraphrase, and include speaker turns, speaker characteristics, accents, tone, emotions, music, ambient sounds, background noise, sound effects, and other notable acoustic events. "
        "When sung vocals or lyrics are discernible, transcribe them as faithfully as possible rather than replacing them with a generic music description."
    )
    messages = [{
        "role": "user",
        "content": [
            {"type": "audio", "audio": audio_path},
            {"type": "text", "text": prompt_text},
        ],
    }]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    audios, _, _ = process_mm_info(messages, use_audio_in_video=False)
    request = {
        "prompt": prompt,
        "multi_modal_data": {"audio": audios},
        "mm_processor_kwargs": {},
    }
    outputs = llm.generate([request], sampling_params=sampling_params)
    print(outputs[0].outputs[0].text.strip())
```

### 3. 🎬 Caption Audio with Video Context

AudioMap uses video frames to help identify speakers, sound sources, and event timing. The caption describes only what you hear.

Use `example.mp4` and a synchronized `example_audio.wav` from the same clip. If you only have the video, use FFmpeg to extract its first audio track as a 16 kHz mono WAV file.

```bash
ffmpeg -i example.mp4 -map 0:a:0 -vn -ac 1 -ar 16000 -c:a pcm_s16le example_audio.wav
```

Save the following code as `caption_audio_visual.py` and run `python caption_audio_visual.py`. Keep `use_audio_in_video=False` because the WAV file already supplies the audio.

```python
import os
from multiprocessing import set_start_method

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from qwen_omni_utils import process_mm_info
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

if __name__ == "__main__":
    set_start_method("spawn", force=True)

    MODEL_PATH = "./checkpoints/Audiomap-7B"
    video_path = "example.mp4"
    audio_path = "example_audio.wav"

    llm = LLM(
        model=MODEL_PATH,
        trust_remote_code=True,
        gpu_memory_utilization=0.85,
        tensor_parallel_size=2,
        limit_mm_per_prompt={"image": 0, "video": 1, "audio": 1},
        max_num_seqs=50,
        max_model_len=32768,
        seed=1234,
    )
    sampling_params = SamplingParams(
        temperature=0.6, top_p=0.95, top_k=20, max_tokens=2048
    )
    processor = AutoProcessor.from_pretrained(
        MODEL_PATH, trust_remote_code=True
    )

    prompt_text = (
        "Provide an exhaustive timestamped caption of the audio track in this video, leaving out no audible detail. "
        "Describe only what is heard in chronological order. "
        "Use timestamp spans in the exact bracket format [MM:SS - MM:SS] before each principal audible event. "
        "For instantaneous events, using the same start and end time is acceptable, such as [00:15 - 00:15]. "
        "Use separate timestamp spans for distinct speech turns, music sections, sound effects, background changes, edits, or transitions. "
        "Overlapping timestamp spans are allowed when events truly overlap. "
        "Avoid tiny low-value micro-timestamps, but do not merge multiple meaningful events into one broad timestamp. "
        "When speech is present, transcribe all discernible spoken content as completely and faithfully as possible rather than summarizing or paraphrasing it. "
        "When sung vocals or lyrics are discernible, transcribe them as faithfully as possible rather than replacing them with a generic music description. "
        "The video may be used only as auxiliary context to help identify speakers, sound sources, and timing, but do not describe any visual content."
    )
    messages = [{
        "role": "user",
        "content": [
            {"type": "video", "video": video_path},
            {"type": "audio", "audio": audio_path},
            {"type": "text", "text": prompt_text},
        ],
    }]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    audios, _, videos = process_mm_info(messages, use_audio_in_video=False)
    request = {
        "prompt": prompt,
        "multi_modal_data": {"video": videos, "audio": audios},
        "mm_processor_kwargs": {},
    }
    outputs = llm.generate([request], sampling_params=sampling_params)
    print(outputs[0].outputs[0].text.strip())
```

### 4. 🕒 Read the Timestamps

Each event starts with `[MM:SS - MM:SS]`. For example, two speakers at `[00:27 - 00:29]` and `[00:28 - 00:30]` overlap for one second. An instantaneous event can have identical start and end times, such as `[00:48 - 00:48]`.


## 📊 Results

Table 2 of the paper reports the scores below. On Omni-Cloze, **A** denotes audio only and **A+V** denotes audio with video.

| Model | Omni-Cloze (A) | Omni-Cloze (A+V) | MMSU | MMAR | MMAU | TACOS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **AudioMap-7B** | **64.6** | **64.9** | **70.2** | 63.3 | **72.4** | **57.4** |
| **AudioMap-3B** | 63.4 | 63.5 | 67.8 | **63.8** | 71.6 | 50.2 |

## 📚 Citation

If you use AudioMap or AudioMapCap-50K in your research, please cite our paper.

```bibtex
@article{rong2026audiomap,
  title={{AudioMap}: Cloze-and-choice reinforcement learning for time-aware dense audio captioning},
  author={Rong, Yan and Ma, Fengji and Li, Xu and Wang, Jinting and Zhang, Chen and Liu, Li},
  journal={arXiv preprint arXiv:2608.09559},
  year={2026}
}
```
