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

**Auto** starts on. Try the Tokyo trip example to combine time, weather and
a distance-based taxi estimate. Nemotron plans up to four independent calls
from your latest question. Expand the summary to see results and sources.
Choose **Off** to disable tools or pick a single tool explicitly.
Web search and Read top result may send a generated query from your latest
message to Tavily and Wikipedia. Weather and local time send a city to
[Open-Meteo](https://open-meteo.com/). Summaries adapt their data and
[GeoNames](https://www.geonames.org/) locations under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for this
[noncommercial demo](https://open-meteo.com/en/terms). No provider keys are used.

Auto uses [ECB reference rates](https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml)
without sending amounts. [Tokyo estimates](https://www.taxi-tokyo.or.jp/english/call/pricelist.html)
cover daytime trips up to 20 km in the 23 wards and exclude congestion, fees,
tolls and surcharges. They are estimates only.

The calculator handles arithmetic, unit conversions and ISO date math. File
search sends UTF-8 TXT, Markdown, CSV or JSON text up to 128 KiB to this
Space only. Change tools or start a new chat to clear the file selection.
File search is manual only. Use public files only. Results and citations
may be inaccurate. Tool execution and parsing are outside the scheduler proof.

One chat turn runs at a time. The model uses attention and recurrent state
within a turn. Each new question replays the conversation from the start.
The app does not log chat text. Please avoid sensitive information.
