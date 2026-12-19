# Experiment integrity

## Running scenarios

The MNIST, LEGO, grayscale GTSRB and RGB GTSRB launchers preserve the existing
model identifiers, both polar mappings, 43 training scenarios, 43 test
scenarios per trained model, and the historical checkpoint/log/matrix names.
Test jobs always pass `--use-prerotated-test-set`. The current model
initialization, seeding, optimizer, augmentation, and validation-loss
calculation are otherwise unchanged.

Each launcher uses the current Python interpreter and preflights all required
dataset files. A missing or empty file stops the invocation before training
or testing. The plan can be inspected without access to datasets:

```bash
python3 cycnn/launcher_MNIST.py --dry-run
python3 cycnn/launcher_LEGO.py --dry-run
python3 cycnn/launcher_GTSRB.py --dry-run
python3 cycnn/launcher_GTSRB_RGB.py --dry-run
```

For a new experiment, choose a separate persistent output root, especially
when running in Docker:

```bash
python3 cycnn/launcher_GTSRB_RGB.py --output-root "$HOME/cycnn-experiment-new"
```

Use a runtime with the declared dependencies and CUDA extension. This command
starts the full scenario grid. It does not retrieve the custom datasets.
`--data-root` overrides the dataset-specific directory when needed.

## Completion and recovery

A new job is complete only after successful process exit, the expected log
completion marker, required nonempty output files and, for tests, agreement
between the confusion counts and reported correct/total sample counts.
The completed log is published after those checks. A local
`.completion.json` record additionally stores the command and size,
modification time and resolved path of relevant inputs/outputs. The source
and dataset files used by the launcher are included in these checks. These
are lightweight local consistency checks. They do not prove cryptographic
identity, the safety or contents of a checkpoint, GPU software identity,
or historical equivalence with another implementation.

- An unchanged, complete job can be reused. Partial or inconsistent existing
  outputs cause an error and remain untouched unless an overwrite is selected.
- Newly failed jobs are archived under `.cycnn_recovery/` in the output
  root and can be retried. Previous files are also archived before an explicit
  overwrite. Recovery files have a `.bak` suffix and are outside the
  historical log/matrix directories. Keep the output root persistent.
- `--reuse-legacy` permits complete historical outputs with no completion
  records after checking their markers and files (and matrix counts for test
  jobs). It prints a warning and does not manufacture verified provenance.
- `--overwrite-models` explicitly archives and reruns training and dependent
  tests. `--overwrite-logs` archives and reruns test jobs only. These flags
  may be expensive when used on the complete grid.
- After an interrupted training run with files left behind, inspect the
  outputs before choosing an overwrite or a fresh output root.
- A lock prevents multiple launchers from using one output root concurrently.
  After a hard process kill it may remain on disk. Verify no launcher or
  training subprocess is active before removing the empty lock directory.

Do not run overwrites against archived publication results unless deliberately
starting a replacement experiment. Standalone calls to `main.py` do not
use launcher receipts or archive/lock handling.

## Confusion matrix contract

For each standalone test, the number of classes is taken from the model's
logit width. Rows are true classes and columns are predicted classes.
Unobserved classes retain zero rows/columns. Counts must be integers,
nonnegative, cover every evaluated sample, and have a diagonal sum equal to
the reported number of correct predictions. No historical matrix files are
rewritten by this code change.

The seed-based split is still entry-based, so different rotations of the
same underlying training image can occur in training and validation.
Changing this split, the validation-loss weighting, or the polar interpolation
would change future training conditions. These methodology changes are
outside this integrity patch.

## Verification

Run the CPU contracts using Python with NumPy:

```bash
cd cycnn
python -m unittest discover -s tests -p test_experiment_integrity.py -v
```

The CI workflow runs them on Linux and Windows. It also checks the four
scenario plans and Python compilation. The existing CUDA/PyTorch equivalence
test is separate and requires the GPU extension and pytest.
