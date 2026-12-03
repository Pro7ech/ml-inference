# FHE Benchmarking Suite, ML Inference: Poulpy submission for CIFAR-10

A submission to the `ml-inference` workload of the [HomomorphicEncryption.org](https://www.HomomorphicEncryption.org) benchmarking suite, `--dataset cifar10`, built on [Poulpy](https://github.com/poulpy-fhe/poulpy), an open-source Rust library for RLWE-based homomorphic encryption. A ResNet-20 runs on one CKKS ciphertext per image, with 19 bootstraps.

It is one implementation with two entries: the backend of the server is a compile-time feature, and the parameters, the keys, the ciphertexts and the results are the same on both.

| Single inference, average of 3 runs | GPU entry | CPU entry |
| --- | --- | --- |
| Server backend | CUDA, one NVIDIA RTX 5090 | AVX-512 IFMA, six cores of an AMD Threadripper PRO 7965WX |
| Measurements | [`measurements/cifar10/cuda/single`](measurements/cifar10/cuda/single) | [`measurements/cifar10/avx512-ifma/single`](measurements/cifar10/avx512-ifma/single) |
| Result | PASS | PASS |
| Encrypted computation, harness timer | 0.125 s | 6.70 s |
| Encrypted computation, server timer | 0.118 s | 6.69 s |
| Model preprocessing, once per key set | 9.13 s | 4.83 s |
| Evaluation keys | 508.0 MiB | 508.0 MiB |
| Encrypted input | 1.0 MiB | 1.0 MiB |
| Encrypted result | 512.1 KiB | 512.1 KiB |

[`submissions/cifar10/README.md`](submissions/cifar10/README.md) has the backends, the timers, the network and how it differs from the harness model, the parameters, the 128-bit security argument and the hardware.

## Run

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# GPU entry.
POULPY_BACKEND=cuda python3 harness/run_submission.py 0 --dataset cifar10 --num_runs 3

# CPU entry: six threads on six cores that share a cache.
POULPY_BACKEND=avx512-ifma RAYON_NUM_THREADS=6 taskset -c 6-11 \
    python3 harness/run_submission.py 0 --dataset cifar10 --num_runs 3
```

## What this fork changes

| Path | Change |
| --- | --- |
| `submissions/cifar10` | the submission, a Rust crate, in place of the reference implementation |
| `scripts/build_task.sh` | builds that crate with cargo for the backend `POULPY_BACKEND` names |
| `scripts/get_openfhe.sh` | fetches nothing: the submission does not use OpenFHE |
| `submissions/mnist`, reference measurements | removed: the scripts above no longer build them |
| `measurements/cifar10/<backend>/single` | the three runs of each entry, moved from `measurements/single`, where the harness writes |
| `harness/` | unchanged |

## License

Apache-2.0, see [LICENSE.md](LICENSE.md).
