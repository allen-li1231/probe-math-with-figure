# Shared paths for UMIACS Nexus (class account). Source from job scripts.
# Everything heavy lives in the 100 GB class-project dir (home is 30 GB, no network scratch).
# NOTE: fall-semester class storage may be archived/deleted from Jan 1 -> copy results back to the Mac repo.
export P=/fs/class-projects/fall2026/cmsc848k/al1231
export ROOT=$P/geo-vlm-probing
export VENV=$P/venv
export HF_HOME=$P/hf
export UV_CACHE_DIR=$P/.uvcache
export UV_PYTHON_INSTALL_DIR=$P/.uvpython
export PATH=$P/tools/bin:$PATH
export PYTHONPATH=$P/tools:${PYTHONPATH:-}
export PY=$VENV/bin/python
export MODEL=${MODEL:-Qwen/Qwen3.5-9B}   # override per job, e.g. MODEL=Qwen/Qwen3.5-9B-Base TAG=qwen35_9b_base
export TOKENIZERS_PARALLELISM=false
