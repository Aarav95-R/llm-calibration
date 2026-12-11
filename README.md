# Does the LLM know when it's wrong?

Calibration, temperature scaling and conformal prediction for small open LLMs
(Qwen2.5-Instruct 0.5B / 1.5B / 3B) on MMLU.

> Work in progress. The full write-up (question, method, results, limitations)
> will be added once results exist. No numbers appear here until they come
> from files in `results/`.

## Setup (Windows, NVIDIA GPU)

Python 3.12 recommended.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Analysis + tests only (CPU, no GPU needed):
pip install -e .[dev]
pytest
```

For inference you also need PyTorch **with CUDA**. On Windows a plain
`pip install torch` installs a CPU-only build, so install it from the CUDA
index first, then the inference extras:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e .[inference]
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last line should print `True`. CUDA 12.6 wheels need an NVIDIA driver
≥ 560; check with `nvidia-smi`.
