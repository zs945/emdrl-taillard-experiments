# EMDRL with 16 internal steps

This repository contains the authors’ EMDRL policy and training records for the revised manuscript. The policy integrates the current graph over 16 internal steps per dispatch decision. Neuronal states reset between evaluations.

| Training run | Weights | Training records |
| --- | --- | --- |
| Full model on 15 × 15 instances | [Ten seeds, final update 256](models/emdrl-t16/ablation) | [Updates and sampled episodes](training/ablation) |
| Shared policy for seven sizes | [Updates 1–50](models/emdrl-t16/taillard) | [Updates, episodes and selection records](training/taillard) |
| OreSat 0 assembly policy | [Updates 1–50](models/emdrl-t16/oresat) | [Updates and sampled episodes](training/oresat) |

The shared policy started from training seed 3. Update 45 had the lowest arithmetic mean makespan on the 14 checkpoint-selection instances. The other 56 Taillard instances were monitored during training and excluded from that criterion. The assembly policy started from shared update 45 and was evaluated after 50 further updates.

[Network parameters and training configuration](models/emdrl-t16/configuration.json) · [Inference code and loading example](models/emdrl-t16) · [Weight checksums](models/emdrl-t16/weights.json)
