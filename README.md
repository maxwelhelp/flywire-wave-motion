# FlyWire Wave Motion

[Читать по-русски](README.ru.md)

A trainable wave field for visual motion direction on a real FlyWire v783 subgraph. A synthetic moving pattern drives 37 fixed L1 cells. The field evolves for 34 ticks, and the class is the group of T4a or T4b detectors with higher average resonator energy on ticks 27–33.

## Architecture

This is a discrete wave field on directed guides. The ON-motion patch contains 442 anatomical neurons and 6,835 signed connections. Subdividing the guides gives 14,287 field cells. The same local update runs at junctions and in guide interiors.

| Part | Computation |
|---|---|
| Axon | A guide carries the emitted amplitude one cell per tick. Its subdivision sets transit time. Retinotopic columns are anatomical data. Depth and transit lengths are modeled. |
| Dendrite | A cell collects incoming amplitudes and mixes the incident and local reference modes with a three-wave interaction. Signed inputs contribute to scattering and inhibition. The reference comes from incoming activity. |
| Neuron | A local resonator receives the converted amplitude and can feed back into the emitted wave. Saturation limits the amplitude. |
| Synapse | A local conversion trace modulates conductance within the same update. |
| Trainable medium | An interpolated 8 × 8 × 8 grid stores four fields for transport, damping, nonlinearity and coupling. These are the only 2,048 trainable coefficients. |
| Output | Two fixed groups of four T4 detectors. Their mean resonator energies determine the answer directly. |

The implementation uses a real traveling amplitude in the released checkpoint. The local mixer uses quadratures internally. A complex traveling-amplitude variant was also trained. Supervised training uses a CUDA echo gradient for the local Hamiltonian split and checkpointed backpropagation through the other updates. All recurrent state belongs to the field.

## Results

On 800 held-out synthetic stimuli, the released model correctly classified **771 (96.38%)**. Every test spatial frequency was held out. On the 376 stimuli whose speed also fell outside the training range, it classified **347 (92.29%)**.

| Change to the refined field | Accuracy on 800 stimuli |
|---|---:|
| Full model | 96.38% |
| Replace the mixer with direct linear coupling | 40.88% |
| Collapse guide interiors to one tick per anatomical connection | 55.88% |
| Remove plasticity | 96.38% |
| Replace bistability with leakage | 96.88% |

In a separate first-fit comparison with a matched training budget, the real field reached 98.44%, the signed-degree-preserving rewired control 74.06%, and the complex field 82.50%. This single training seed and rewire draw support testing topology further. The synthetic benchmark favored the hand-built Reichardt detector (100%) and a GRU trained with a larger budget (98.75% on the 800 examples). The controls establish a contribution from delay and nonlinear mixing in this field. A benefit from complex propagation, bistability or plasticity has yet to be shown for this task. [Measurements](results)

On one Tesla P40, median single-episode inference took **4.53 ms** in the sparse CUDA executor and **133.14 ms** in the PyTorch implementation of the same field. This measures executor speed. Comparisons of runtime with conventional models, hardware energy and performance on real camera recordings remain open. [Timing record](results/refined/cuda.json)

## Run

Requires Python, CUDA-enabled PyTorch and a CUDA toolkit with support for your GPU. Use an architecture flag matching your device. The example targets Tesla P40.

```bash
python -m pip install -r requirements.txt
bash scripts/fetch-data.sh
nvcc -O3 -arch=sm_61 --shared -Xcompiler -fPIC wave_motion/sparse.cu -o wave_motion/libsparse.so
python -m wave_motion.demo --verify
```

The demo runs the shipped coefficients on GPU and compares the first batch of detector energies and predictions with the PyTorch reference. The reference patch has 442 FlyWire neurons and the default run yields 771 correct out of 800. To train and run the matched controls, use these commands.

```bash
python -m wave_motion.motion --data data --columns data/column_assignment.csv.gz \
  --output runs/first-fit --variants real wave rewired-real linear-real gru \
  --steps 65 --test 160 --batch 4 --eval-batch 8

python -m wave_motion.motion --data data --columns data/column_assignment.csv.gz \
  --output runs/refined --variants real --steps 70 --test 400 --test-seed 711 \
  --seed-offset 65 --batch 4 --eval-batch 8 --resume runs/first-fit/real.npy \
  --relative-gate --logit-scale 2 --activity-cost 0.32 --lr 0.012
```

## Where to use it

Start with short-window local motion from event cameras. The relevant signal is a pattern of nearby events with consistent relative timing, such as a moving edge. First measure accuracy versus latency on controlled recordings with changes in speed, contrast and background events. Then add the OFF-motion T5 pathway and four directions, and evaluate local flow on real data. Compare against Reichardt and a compact event-network baseline at matched quality, including end-to-end latency and event throughput. [DSEC benchmark](https://dsec.ifi.uzh.ch/)

The FlyWire and Codex data are fetched separately with pinned checksums. Follow the data terms and cite the FlyWire contributors. The model uses an annotated patch and simulated wave dynamics. Related vision models have already used the FlyWire connectome to study optic-flow computations. [FlyWire data and attribution](https://flywire.ai/guidelines) · [Connectome-constrained visual model](https://doi.org/10.1038/s41586-024-07939-3)
