# Dental AI v4.1

Dental AI is a research prototype that highlights suspected caries in permanent-dentition bitewing radiographs. The detector combines two YOLO checkpoints and checks their SHA-256 hashes before inference. See [the research protocol](project/PROTOCOL.md) for the evaluation design and its limitations.

## Run inference

Install the dependencies listed in `requirements-demo.txt`. The original demo used Python 3.13 on macOS. Run from the repository root with an image or directory of images you have permission to use.

```bash
python -m pip install -r requirements-demo.txt
python project/run_v41.py --input "/path/to/bitewings"
```

The command writes annotated PNGs and `predictions.json` to a new folder under `project/outputs/`. The default `precision` mode uses the validation-selected threshold of 0.37. Use `--threshold balanced` for the 0.16 setting. The outputs are for research use only.

## Research files

The repository includes the active v4.1 source, two inference checkpoints, research scripts, and their tests. The original radiographs, annotations, prior models, reports, and archives stay in the local research folders. The comparative demo (`run_demo.sh`) and the training, evaluation, and data-integrity checks require those local assets.

The research data came from *Dental caries in bitewing radiographs*, version 1, by Jan Kybic, Antonín Tichý, and Lukáš Kunt, Mendeley Data, DOI 10.17632/4fbdxs7s7w.1, CC BY-NC 3.0.

The geometry and metrics tests use synthetic fixtures. Install `pycocotools` for those tests and run:

```bash
python -m pip install pycocotools==2.0.11
python -m unittest discover -s project/tests -k Geometry
python -m unittest discover -s project/tests -k Metrics
```
