# Encrypted ResNet-20 on CIFAR-10 with Poulpy

A submission to the `ml-inference` workload of the [FHE benchmarking suite](https://github.com/fhe-benchmarking/ml-inference), `--dataset cifar10`, built on [Poulpy](https://github.com/poulpy-fhe/poulpy), an open-source Rust library for RLWE-based homomorphic encryption (Apache-2.0).

One image is one CKKS ciphertext. The server evaluates a ResNet-20 on it, with 19 bootstraps, and returns one ciphertext that holds the ten logits.

## One implementation, several backends

Poulpy writes a scheme once, against a hardware abstraction layer, and a backend implements that layer. Here the backend of the server is a cargo feature. The parameters, the keys, the ciphertexts and the circuit are the same on every backend, and so is the result, bit for bit.

| Entry | `POULPY_BACKEND` | Feature | Backend | Arithmetic | Runs on |
| --- | --- | --- | --- | --- | --- |
| GPU | `cuda` | `enable-cuda` | `NTT4x30Cuda` | four 30-bit NTT primes | an NVIDIA GPU |
| CPU | `avx512-ifma` | `enable-ifma` | `NTT3x42IfmaRayon` | three 42-bit NTT primes | AVX-512 IFMA, Rayon |
| not measured | `portable` | none | `NTT4x30Portable` | four 30-bit NTT primes | any CPU, one thread |

`scripts/build_task.sh` builds for `POULPY_BACKEND`, or for what the machine has: a GPU, else AVX-512 IFMA, else portable, and in every case for the CPU of the machine (`-C target-cpu=native`). On one key set and one encrypted image, the IFMA and the portable servers return the same file, and Poulpy tests the CUDA backend bit for bit against the portable one. The client is the same code on every build.

## Results

Single inference, average of three runs of `python3 harness/run_submission.py 0 --dataset cifar10 --num_runs 3`.

| | GPU, `cuda` | CPU, `avx512-ifma` |
| --- | --- | --- |
| Measurements | [`measurements/cifar10/cuda/single`](../../measurements/cifar10/cuda/single) | [`measurements/cifar10/avx512-ifma/single`](../../measurements/cifar10/avx512-ifma/single) |
| Hardware | one NVIDIA RTX 5090 | six cores of an AMD Threadripper PRO 7965WX |
| Result | PASS, three runs | PASS, three runs |
| Encrypted computation, harness | 0.123 s | 6.65 s |
| Encrypted computation, server | 0.117 s | 6.64 s |
| Model preprocessing, once per key set | 6.96 s | 4.74 s |
| Key generation | 1.75 s | 1.77 s |
| Input encryption | 0.03 s | 0.03 s |
| Result decryption | 0.04 s | 0.03 s |
| Evaluation keys | 508.0 MiB | 508.0 MiB |
| Encrypted input | 512.1 KiB | 512.1 KiB |
| Encrypted result | 512.1 KiB | 512.1 KiB |

| Accuracy | |
| --- | --- |
| In the clear, as trained, 10,000 test images | 93.07% |
| In the clear, as the server evaluates it, 10,000 test images | 92.72% |
| Encrypted, the 1,000 images of the medium instance | 91.9% |

## Run

Linux on x86-64, [rustup](https://rustup.rs) and the Python packages of `requirements.txt`. The GPU entry needs an NVIDIA GPU with 4 GiB free and the CUDA toolkit, the CPU entry AVX-512 F, VL and IFMA.

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# GPU entry.
POULPY_BACKEND=cuda python3 harness/run_submission.py 0 --dataset cifar10 --num_runs 3

# CPU entry: six threads on six cores that share a cache.
POULPY_BACKEND=avx512-ifma RAYON_NUM_THREADS=6 taskset -c 6-11 \
    python3 harness/run_submission.py 0 --dataset cifar10 --num_runs 3
```

The first build fetches the toolchain and Poulpy at the revision `Cargo.toml` pins. The harness writes a run to `measurements/single`: the runs committed here were moved to `measurements/cifar10/<backend>/single`.

## Stages

| Stage | Does | Writes, under `io/<instance>/` |
| --- | --- | --- |
| `client_key_generation` | draws the secret, generates the evaluation keys | `secret_key/`, `public_keys/` |
| `server_preprocess_model` | starts the server: loads the keys, prepares them, encodes the network | `server.sock`, `server.log` |
| `client_preprocess_input` | in the clear: normalizes each channel, `(x - mean) / std` | `intermediate/images.bin` |
| `client_encode_encrypt_input` | one ciphertext per image | `ciphertexts_upload/images.bin` |
| `server_encrypted_compute` | asks the server for the inferences | `ciphertexts_download/logits.bin`, `server_reported_steps.json` |
| `client_decrypt_decode` | decrypts the ten logits | `intermediate/logits.bin` |
| `client_postprocess` | in the clear: the label is the largest logit | `encrypted_model_predictions.txt` |

Only the normalization and the argmax run in the clear. The server is one process for the whole run: what it sets up cannot pass through a file, so the preprocessing stage starts it and the computation stage connects to it over a Unix socket. It reads `public_keys/` and `ciphertexts_upload/` only, and stops with the harness.

## Server timers

From `server_reported_steps.json`. The preprocessing timers are paid once, in `server_preprocess_model`.

| Timer | Covers | GPU | CPU |
| --- | --- | --- | --- |
| Preprocessing: key loading | the keys, from the disk | 0.29 s | 0.30 s |
| Preprocessing: model setup | bootstrap compiled, keys prepared, weights encoded | 4.80 s | 4.44 s |
| Preprocessing: warm-up | GPU only, on zeros: a first inference compiles the kernels and builds the device tables, most of the time, then the circuit is captured as a graph, about 0.3 s | 1.85 s | none |
| Ciphertext I/O | images read, logits written | under 1 ms | under 1 ms |
| Encrypted computation | the inferences | 0.117 s | 6.64 s |
| Total | I/O and computation | 0.117 s | 6.64 s |

The harness timer adds the start of the stage's process and the socket. A batch is evaluated one image after the other.

## The network

A ResNet-20 as in He et al., [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385), trained in PyTorch with the exact ReLU and evaluated without retraining, batch norms folded into the convolutions. The weights are in [`examples/resnet20`](https://github.com/poulpy-fhe/poulpy/tree/main/examples/resnet20) of Poulpy, with the client, the server and the cleartext network.

| | Harness model, `harness/cifar10/resnet20.py` | This submission |
| --- | --- | --- |
| Depth, widths, pooling, head, input normalization | 20 layers, 16, 32 and 64 channels | same |
| Shortcut at a stride of 2 | 1 by 1 convolution and batch norm | every other sample, new channels padded with zeros (option A of He et al.) |
| Activation | ReLU | trigonometric polynomial of degree 15, 4 levels |
| Rows of the first stage | padded with zeros | not padded: a read past a row lands on the next row |
| Weights | trained by the harness on first use | trained for this submission, 240 epochs, compiled in |

A layer:

1. SlotsToCoeffs moves the activation from the slots to the coefficients. The convolution, its bias and the shortcut are folded into the last factor of that transform: a convolution costs no level and no key of its own.
2. The bootstrap raises the modulus, CoeffsToSlots moves the result back to the slots, and the modular reduction leaves each sample on the unit circle.
3. The ReLU is a polynomial on that circle.

The first layer skips step 1: the client encrypts the image in the coefficients, and its convolution is three plaintext products, on the image and on two of its rotations.

An inference is 19 such layers and the pooled linear head. On the GPU the circuit is captured once as a graph of 23,845 kernel launches and replayed for every image: 0.117 s, against 0.12 to 0.15 s when the host issues the launches one by one.

## Parameters

CKKS, from `poulpy-ckks`. A polynomial modulo `2^k` is held in limbs of base `2^53`, in place of a residue number system.

| | |
| --- | --- |
| Ring | `Z[X] / (X^N + 1)`, `N = 2^15`, 16,384 real slots |
| Scale | `2^28` |
| Ciphertext modulus | `2^552` at its widest, after the raise of a bootstrap |
| Encrypted image, encrypted logits | modulus `2^49`, modulus `2^34` |
| Evaluation keys | rotation keys, relinearization key, two encapsulation keys, moduli up to `2^850` |
| Secret key | ternary, Hamming weight 1,024 |
| Ephemeral secret of the bootstrap | ternary, Hamming weight 32 |
| Error | discrete Gaussian, standard deviation 3.2 |
| Bootstrap | S2C-first, with the sparse-secret encapsulation of [eprint 2022/024](https://eprint.iacr.org/2022/024) |
| Bootstrap failure | below `2^-69` per coefficient, `2^-50` per inference |

## Security

128 bits against a semi-honest server, which sees the evaluation keys and the ciphertexts, never a secret or a decryption. Every object it sees is an RLWE sample under one of two secrets. Each is checked against the 128-bit table of [rlwe-params](https://github.com/jdumezy/rlwe-params) v0.3.0, at the exact Hamming weight of its secret:

| Secret | Objects under it | Widest modulus | Largest at 128 bits, `N = 2^15` |
| --- | --- | --- | --- |
| Secret key, weight 1,024 | ciphertexts, rotation keys, relinearization key, sparse-to-dense key | `2^850` | `2^850` |
| Ephemeral secret, weight 32 | dense-to-sparse key | `2^121` | `2^128` |

The table gives the largest modulus at which every attack of these estimators costs at least `2^128`, under the MATZOV cost model and the geometric series assumption, with a Gaussian error of standard deviation 3.2 and unlimited samples:

| Estimator | Attacks |
| --- | --- |
| [lattice-estimator](https://github.com/malb/lattice-estimator), Albrecht, Player and Scott | uSVP, BDD and dual, with their hybrids |
| [mlwe-hybrids](https://github.com/TabOg/mlwe-hybrids), Ogilvie, [eprint 2026/279](https://eprint.iacr.org/2026/279) | primal hybrids over the rotations of the ring, for sparse secrets |
| [lattice-estimator, fork of L. Pulles](https://github.com/ludopulles/lattice-estimator/tree/primal-meet-hybrid-mlwe) | primal Meet-LWE hybrid of [eprint 2022/1473](https://eprint.iacr.org/2022/1473), for sparse secrets |

- Both secrets are sparse, which Table 5.2 of the [security guidelines](https://doi.org/10.62056/anxra69p1) of Bossuat et al. does not cover. For a uniform ternary secret the table used here gives the `2^868` of that Table 5.2.
- The secret of weight 32 exists inside the bootstrap only, at the lowest modulus: the one object under it is the dense-to-sparse key.
- Poulpy refuses to build a parameter set the table does not allow. `build/parameters` prints these figures and runs the check.
- These are estimates against known attacks, not proofs. CKKS decryptions are approximate: this benchmark publishes labels only.

## Batch instances

The harness cannot run them for `--dataset cifar10` yet ([issue 27](https://github.com/fhe-benchmarking/ml-inference/issues/27)), so no results file is committed. The stage binaries take any size: the medium accuracy above comes from running them by hand on the GPU, on the images `harness/generate_input.py 2 --dataset cifar10` exports.

## Changes outside this directory

| Path | Change from the upstream repository |
| --- | --- |
| `scripts/build_task.sh` | builds this crate with cargo, for the backend `POULPY_BACKEND` names and the CPU of the machine |
| `scripts/get_openfhe.sh` | fetches nothing: the submission does not use OpenFHE |
| `submissions/mnist`, reference measurements | removed: the scripts above no longer build them |
| `measurements/cifar10/<backend>/single` | the three runs of each entry, moved from `measurements/single`, where the harness writes |
| `harness/`, `README.md`, `measurements/README.md` | unchanged |

## Hardware and software

| | |
| --- | --- |
| GPU | one NVIDIA GeForce RTX 5090, 32 GiB, driver 595.71, CUDA 13.2; the server uses about 3.5 GiB |
| CPU | AMD Ryzen Threadripper PRO 7965WX, 24 cores; the CPU entry uses six, which share one 32 MiB cache |
| Memory | 128 GiB |
| OS | Ubuntu 24.04, Linux 6.8 |
| Rust | nightly-2026-05-14 |
| Poulpy | the revision pinned in `Cargo.toml` |

The client stages run on one CPU thread on both entries.

## License

Apache-2.0, as the repository. CIFAR-10 is from A. Krizhevsky, [Learning Multiple Layers of Features from Tiny Images](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf), 2009.
