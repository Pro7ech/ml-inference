# Measurements

When running `python ./harness/run_submission.py <some-variant>`, it will generate measurement files in a sub-directory under this directory.
Specifically, the sub-directories that it uses are `single`, `small`, `medium` and `large` for the ml-inference variants.

If it is run with argument `--num_runs <n>` it will generate `<n>` measurements files called `results-1.json`, ..., `results-<n>.json`, all in the same sub-directory.

Before submitting your implementation, run the `run_submission.py` script with argument `--num_runs 3` for each variant of the workload that you want to submit. Then commit all these results file to your fork, the average of these three runs will be the numbers reported for your submission.

## Results for the Poulpy submission

The submission has two entries, one per backend of the server, and the harness writes every run to `single`. Each run was moved from there to `<dataset>/<backend>/single`:

| Entry | Directory | Command |
| --- | --- | --- |
| GPU, one NVIDIA RTX 5090 | `cifar10/cuda/single` | `POULPY_BACKEND=cuda python3 harness/run_submission.py 0 --dataset cifar10 --num_runs 3` |
| CPU, six cores of an AMD Threadripper PRO 7965WX | `cifar10/avx512-ifma/single` | `POULPY_BACKEND=avx512-ifma RAYON_NUM_THREADS=6 taskset -c 6-11 python3 harness/run_submission.py 0 --dataset cifar10 --num_runs 3` |

The hardware and what each timer covers are in [`submissions/cifar10/README.md`](../submissions/cifar10/README.md).
