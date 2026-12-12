# Handwritten Digit Generator: DCGAN in Keras

Generating realistic MNIST handwritten digits with Deep Convolutional GANs in TensorFlow/Keras, from a fully connected baseline through four DCGAN versions, every one scored with the same FID and Inception Score code.

![Conditional DCGAN samples, one column per digit](results/v4/B_ema_epoch_100.png)

## Results

All scores use 10,000 generated images. **FID** uses Inception-v3 (ImageNet) features against the 10,000 MNIST test images; lower is better. **IS** uses an MNIST classifier (99% test accuracy), the standard recipe for MNIST; higher is better, and real MNIST scores 9.76.

| Model | Notebook | FID ↓ | IS ↑ |
|---|---|---|---|
| Baseline GAN (fully connected) | `01` | 117.5 | 6.52 |
| DCGAN v1 (TensorFlow tutorial architecture) | `01` | 29.9 | 7.63 |
| DCGAN v2: spectral norm, label smoothing, EMA, Adam β₁ = 0.5 | `02` | 29.5 | 7.15 |
| DCGAN v3: SNGAN recipe (hinge loss, TTUR, wider D) | `03` | 38.6 | 6.32 |
| **Conditional DCGAN v4 (setting B, epoch 100)** | `04` | **8.56** best of 3 runs (mean 9.04) | **9.74** |
| Real vs real (train vs test, the floor) | `03` | 1.75 | 9.76 |

**Headline:** FID fell from 117.5 (baseline) to 8.56 (conditional DCGAN, best of three runs), a **13.7× improvement**. The unconditional DCGAN reaches IS **7.2** (v2, 7.15).

### Run-to-run variation (v4, setting B, epoch 100, raw generator)

The conditional DCGAN was trained three times with identical code and seed; GPU training is not bit-for-bit deterministic.

| Run | FID | IS | File |
|---|---|---|---|
| 1 | 8.56 | 9.74 | `results/v4/results_v4.json` |
| 2 | 9.42 | 9.72 | `results/v4/results_v4_run2.json` |
| 3 | 9.13 | 9.68 | `results/v4/results_v4_run3.json` |
| **Mean ± std** | **9.04 ± 0.44** | **9.71** | |

The trained generator from run 3 (FID 9.13) is included: `results/v4/B_generator_raw_epoch_100_run3.keras`. Load it with `tf.keras.models.load_model(...)` and call it with `[noise (n, 100), labels (n,)]`.

## What changed between versions

1. **v1** reproduces the TensorFlow DCGAN tutorial (`00`) and adds a fully connected baseline trained under identical settings, so the gain from convolutions is isolated: FID 117.5 → 29.9.
2. **v2** adds spectral normalisation on the discriminator, one-sided label smoothing, an exponential moving average (EMA) of generator weights and Adam(2e-4, β₁ = 0.5). FID barely moved (29.5): the normalised discriminator became too weak, its loss sitting near chance.
3. **v3** applies the SNGAN recipe (hinge loss, separate learning rates for G and D, wider discriminator, 150 epochs). It did worse (38.6) and produced less varied digits: settings tuned for CIFAR-scale models did not transfer.
4. **v4** conditions both networks on the digit label (cDCGAN; Mirza & Osindero, 2014), keeping the DCGAN conv layout. With DCGAN-paper optimiser settings (Adam 2e-4, β₁ = 0.5, batch 128) it reaches FID 8.56 at epoch 100.

## Repository layout

```
notebooks/
  00_original_tutorial_dcgan.ipynb     original DCGAN (TensorFlow tutorial)
  01_DCGAN_vs_Baseline_IS_FID.ipynb    v1 + baseline, evaluation pipeline
  02_DCGAN_v2_Improved.ipynb           v2
  03_DCGAN_v3_SNGAN.ipynb              v3 + real-vs-real FID floor
  04_cDCGAN_v4_Conditional.ipynb       v4 conditional DCGAN (two settings)
results/v1 … v4/                       scores (JSON), sample grids, loss curves
```

## Reproduce

Open a notebook in Google Colab, choose **Runtime → Change runtime type → T4 GPU**, then **Run all**. Each one downloads a zip of its results. Run times on a T4: v1 ≈ 30 min, v2 ≈ 25 min, v3 ≈ 50 min, v4 ≈ 60 min. GPU training is not bit-for-bit deterministic, so reruns land close to, not exactly on, these numbers.

## Stack

Python, TensorFlow/Keras, NumPy, SciPy (matrix square root for FID), Matplotlib.

## References

- Goodfellow et al., *Generative Adversarial Nets*, 2014
- Radford, Metz, Chintala, *Unsupervised Representation Learning with Deep Convolutional GANs*, 2015
- Mirza & Osindero, *Conditional Generative Adversarial Nets*, 2014
- Heusel et al., *GANs Trained by a Two Time-Scale Update Rule* (FID, TTUR), 2017
- Salimans et al., *Improved Techniques for Training GANs* (Inception Score, label smoothing), 2016
- Miyato et al., *Spectral Normalization for GANs*, 2018
