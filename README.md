# COG-JEPA: Cognitive Predictive Memory Architecture

An experimental vision-memory research prototype intended for local Apple Silicon use. It is not a validated production system.

## Features

- **Video Pipeline** - Process video frames with JEPA (Joint Embedding Predictive Architecture)
- **Surprise Detection** - Detect unexpected events based on prediction errors
- **Semantic Memory** - Store and query events using memory gates
- **Image Search** - Semantic search across uploaded images using MiniLM embeddings
- **Unified Search** - Cross-modal search across both images and video events
- **Web Dashboard** - Gradio-based UI for real-time visualization

## Implementation and limits

- The current visual encoder is a locally initialized PyTorch CNN producing 512-dimensional latents. `SmolVLMEncoder` is a compatibility wrapper; the configured SmolVLM model name does not mean pretrained SmolVLM inference is active.
- Predictive context, surprise scoring, online predictor updates, and the memory gate are experimental. The current memory store persists JSON-line events, not a deployed Cognee knowledge graph.
- The optional local GGUF Llama model is used when configured and available; the pipeline has a rule-based reasoning fallback. Semantic search and captioning have separate optional model dependencies. No scientific accuracy, latency, or production-readiness claim is established by the offline CLI checks.
- The Flask API and Gradio dashboards bind to loopback (`127.0.0.1`) by default. They have no multi-user authentication or isolation; do not expose them to the internet, tunnel them, or use real sensitive media. Use only consenting/synthetic data.

## Requirements

- Python 3.11+
- Apple Silicon Mac with MPS recommended; CPU fallback is present but performance is unverified
- 16GB RAM recommended

## Installation

```bash
# Clone the repo
git clone https://github.com/siddugarlapati/Cog_JEPA.git
cd Cog_JEPA

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt

# Install sentence-transformers (for semantic search)
pip install sentence-transformers
```

## Usage

### Dependency-free CLI checks

```bash
python -B main.py --help
python -B -m unittest discover -s tests -p test_cli.py -v
```

These checks validate command dispatch and local-only defaults without downloading models or running the research pipeline.

### Test Mode
```bash
python main.py --mode test --frames 20 --no-llm
```
`--no-llm` skips the local GGUF reasoner but still requires the Python ML dependencies and may use the optional captioning model. First-time model-backed runs may download model assets. This is not an offline-only test.

### Web Dashboard
```bash
python main.py --mode dashboard
```
Then open http://localhost:7860

### Webcam Mode
```bash
python main.py --mode webcam
```

### API Server
```bash
python main.py --mode api
```

## Project Structure

```
cog_jepa/
├── main.py              # Entry point
├── config.py            # Configuration
├── requirements.txt     # Dependencies
├── setup.sh            # Setup script
├── encoder/            # Vision encoders
├── jepa/               # JEPA components
├── memory/             # Memory system
├── reasoning/          # LLM reasoner
├── pipeline/           # Video pipeline
├── search/             # Semantic search
├── api/                # Flask API
└── ui/                 # Dashboard
```

## License

MIT