# Modal runs

Use the standard `train_worked.sh` and `eval.sh` commands to reproduce the model and score. These are historical records. The training wrapper reads the old checkpoint directory. The current training command prints a new directory under `/tmp` for each run.

- [Training](modal_worked_train.py) used one H100. The original checkout called the worked training script `train.sh`. In this branch the same recipe is in `train_worked.sh`. The wrapper now locates the checkout relative to this directory.
- [Initial evaluation](modal_worked_eval.py) used the saved adapter from that run. We kept the complete pair for seed 1. The default here selects just that pair.
- [Repeated evaluation](modal_repeat.py) uses the public adapter. For this script the input directory is `clean/competition/gen_shift` under the launch directory, exported from the public checkout at eba762e7. It contains only the public evaluation code and its supporting files. The evaluation downloads the test sets from the dataset repository.

The original training volume was removed after export. Published results are under [measurements](../measurements/).

The [direct-answer run](direct.md) used a separate volume.
