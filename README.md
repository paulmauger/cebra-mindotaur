# Usage

(expects a MOUSE_NAME.json - you might have to rename those files.)
## Raw (x, y) position decoding

```bash
python cebra_single.py --mouse M1199_PAG --data-dir /path/to/dataset
```

## Linearized U-maze coordinate decoding

```bash
python cebra_single_linear.py --mouse M1199_PAG --data-dir /path/to/dataset
```

## Options

| Argument | Default | Description |
|---|---|---|
| `--mouse` | (required) | Mouse/region identifier |
| `--data-dir` | (required) | Directory containing parquet and json files |
| `--output-dir` | `results` | Directory for output figures and metrics |
| `--device` | `auto` | `auto`, `cuda`, or `cpu` |
| `--stride` | `4` | Stride |
| `--window` | `108` | Window size |
| `--model-architecture` | `offset20-model` | CEBRA model architecture |
| `--output-dimension` | `4` | Embedding dimensionality |
| `--time-offsets` | `20` | Time offsets |
| `--batch-size` | `512` | Batch size |
| `--learning-rate` | `3e-4` | Learning rate |
| `--max-iterations` | `10000` | Training iterations |
| `--conditional` | `time_delta` | CEBRA conditional |

## Output

Both scripts produce the following files in `--output-dir`:

```
{mouse}_trajectory_knn.png
{mouse}_trajectory_ridge.png
{mouse}_spatial_knn.png
{mouse}_spatial_ridge.png
{mouse}_embeddings.png
{mouse}_loss.png
{mouse}_metrics.csv
```
