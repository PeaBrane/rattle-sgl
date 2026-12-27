---
title: Rattle Chat
emoji: 🪇
colorFrom: gray
colorTo: green
sdk: gradio
sdk_version: 6.34.0
python_version: '3.12'
app_file: app.py
models:
- nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16
pinned: false
short_description: Nemotron 3 Nano chat with a checked Rattle scheduler
---

# Rattle Chat

This experiment runs [NVIDIA Nemotron 3 Nano 30B A3B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)
on shared ZeroGPU under the NVIDIA Nemotron Open Model License. It requests
an xlarge grant, which consumes visitor quota at twice the standard rate.
If the GPU is busy or quota runs out, try again later. There is no paid fallback.

A checked Rattle scheduler issues each prefill and decode ticket. Gradio,
Python and PyTorch handle HTTP, tokenization and model execution. The checks
cover individual scheduler transitions and exclude the model and CUDA.
Duplicates need a private scheduler release.

One chat turn runs at a time. The model uses attention and recurrent state
within a turn. Each new question replays the conversation from the start.
The app does not log chat text. Please avoid sensitive information.
