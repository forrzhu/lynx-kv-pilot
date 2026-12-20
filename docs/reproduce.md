# Reproduce the pilot

Verify the saved token sequences with Python alone.

```sh
python verify_artifacts.py
```

To rerun the experiment, install the dependencies in a virtual environment on a machine with one visible CUDA GPU. The recorded run used Python 3.14.4 and a Tesla T4. The runner downloads the pinned Qwen model from Hugging Face as needed. The optional `prepare_model.py` script can stage the pinned snapshot for offline runs.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
mkdir -p reproduced
(cd reproduced && CUBLAS_WORKSPACE_CONFIG=:4096:8 python ../run_pilot.py --output results)
```

To independently check and plot the saved replay, copy the two tools into the replay directory. The replay directory contains both the generated inputs and measurements.

```sh
python -m pip install -r requirements-analysis.txt
cp verify_artifacts.py analyze.py reproduced/
python reproduced/verify_artifacts.py
python reproduced/analyze.py
```
