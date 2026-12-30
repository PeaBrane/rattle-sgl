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
- Qwen/Qwen3-0.6B
pinned: false
short_description: Streaming Qwen3 chat with a checked Rattle scheduler
---

# Rattle Chat

This experimental chat runs Qwen3-0.6B on shared ZeroGPU. A checked Rattle
scheduler plans each step and owns the prefix cache. The Rust executor
runs BF16 CUDA kernels, captures decode graphs and transfers KV. Python
handles the Gradio request, tokenizer and GPU grant. The scheduler
checks cover individual transitions. They do not verify CUDA or the model.

One chat turn can run at a time. Try again later if the Space is busy or
GPU quota runs out. There is no external inference service. The app uses a
private scheduler release, so a duplicate cannot run on its own.

Please avoid sensitive information. Chat history travels with each turn.
The app keeps one temporary cache for consecutive turns and clears it on
a session switch, cancellation or idle timeout. It does not log chat text.
