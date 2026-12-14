#!/usr/bin/env bash
# Run the GPU notebooks as scripts and print each result as soon as it finishes.
# Colab/Kaggle cell (GPU runtime, internet on):
#   !git clone -q https://github.com/suhanisinghal274/sdft-small repo
#   !cd repo && bash scripts/run_all.sh
# Optional: pass notebook names to run a subset, e.g. `bash scripts/run_all.sh 03_sft_lora 03b_kl_divergence`
set -u
cd "$(dirname "$0")/.."

# 1. Fail fast without a GPU.
if ! nvidia-smi -L >/dev/null 2>&1; then
  echo "NO GPU: set the accelerator to a T4 GPU and run again."; exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# 2. Keep the platform's CUDA build of torch: pin it so pip can't replace it, and install only what's missing.
pip freeze | grep -E '^torch==' > /tmp/torch-pin.txt
pip install -q -c /tmp/torch-pin.txt peft trl "lm-eval[ifeval]" 2>&1 | grep -viE 'dependency resolver|requires|incompatible' | tail -3
# Old preinstalled torchao (e.g. 0.10 on Kaggle) makes recent peft refuse to load LoRA; nothing here uses it.
pip uninstall -y -q torchao 2>/dev/null || true
python -c "import torch; assert torch.cuda.is_available(), 'torch has no CUDA'; print('torch', torch.__version__, '| CUDA ok')" || exit 1

# 3. Run each notebook on one GPU; results/*.json are written by the notebooks themselves.
export CUDA_VISIBLE_DEVICES=0 MPLBACKEND=Agg PYTHONUNBUFFERED=1
mkdir -p results logs
for nb in ${@:-01_data_and_baselines 02_sdft 03_sft_strong}; do
  t0=$(date +%s)
  python "src/$nb.py" > "logs/$nb.log" 2>&1; code=$?
  echo "== $nb exit $code ($(( ($(date +%s) - t0) / 60 )) min)"
  tail -4 "logs/$nb.log"
done

echo "== RESULTS"
for f in results/*.json; do echo "-- $f"; cat "$f"; echo; done
cp -r results logs /kaggle/working/ 2>/dev/null || true   # keep outputs in a Kaggle version
echo ALLDONE
