<h1 align="center">PocketDTA</h1>

<p align="center">
  <strong>Predicting drug–target affinity from the 3D geometry of binding pockets</strong><br>
  <em>Bioinformatics · 2024</em>
</p>

<p align="center">
  <a href="https://doi.org/10.1093/bioinformatics/btae594">Paper</a> &nbsp;·&nbsp;
  <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC11502498/">Full text</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

**PocketDTA** combines protein sequences and 3D pocket graphs with molecular fingerprints and GraphMVP embeddings. A GVP-GNN encodes the geometry of up to three predicted pockets. Bilinear attention then connects drug features to pocket residues for affinity prediction.

## Results

| Dataset | MSE ↓ | Concordance index ↑ | Pearson ↑ |
| :--- | ---: | ---: | ---: |
| **Davis** | **0.177** ± 0.013 | 0.903 ± 0.005 | 0.887 ± 0.008 |
| **KIBA** | **0.140** ± 0.004 | 0.892 ± 0.002 | 0.896 ± 0.003 |

[Table 2 of the paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11502498/#btae594-T2) reports means and standard deviations over five runs on the filtered datasets, with random 80/10/10 train, validation and test splits. Each run used **200 epochs**. The [default configuration](./configs/default_config.yaml) runs for **2 epochs** for a quick check.

![PocketDTA architecture integrating drug features, protein sequences and 3D binding pockets through bilinear attention](./PocketDTA.jpg)

## Quick start

### 1. Set up the environment

```bash
git clone https://github.com/ZhaoLongSYSU/PocketDTA.git
cd PocketDTA
conda create -n pocketdta python=3.7 -y
conda activate pocketdta
```

Use **Linux** with a GPU available as `cuda:0` for the [GraphMVP featurizer](./src/featurizers/molecule.py). The [environment snapshot](./requirements.txt) lists PyTorch 1.13.0 (CUDA 11.7), PyTorch Geometric 2.3.1 and RDKit 2023.3.2. Replace the local `file:///` paths with compatible packages and PyG wheels before installing.

### 2. Configure the protein encoder

The [Davis](./dataset/Davis) and [KIBA](./dataset/KIBA) directories already include `process.csv`, `GraphMVP.pth` and pocket graphs for the top 1, 2 and 3 pockets. Keep these directories writable for the feature cache.

Update the paths in [protein.py](./src/featurizers/protein.py) for the encoder you plan to use.

- **ProtBert · Davis** — Set both `from_pretrained` calls in `ProtBertFeaturizer` to `Rostlab/prot_bert` or a local copy of the model and tokenizer.
- **ESM-2 · KIBA** — In `ESMFeaturizer`, point `torch.hub.set_dir` to a writable cache or remove that line to use the default cache.

### 3. Train and evaluate

For a short Davis run with ProtBert and the top three pockets, run the following from the repository root.

```bash
python main.py --task Davis --r 0
```

For longer runs, select the encoder explicitly. Changing `--task` alone keeps the default ProtBert encoder.

```bash
python main.py --task Davis --target-seq-featurizer ProtBertFeaturizer --epochs 200 --r 0
python main.py --task KIBA --target-seq-featurizer ESMFeaturizer --epochs 200 --r 0
```

[main.py](./main.py) selects the checkpoint with the lowest validation MSE. Find the weights, logs and `results_test_seed*.txt` in `output/<task>-model-<timestamp>-<replicate>/`.

<details>
<summary><strong>Preprocessing, additional experiments and attention weights</strong></summary>

| Goal | Entry point |
| :--- | :--- |
| Rebuild the datasets | [Davis guide](./data_preprocess/Davis/README.md) · [KIBA guide](./data_preprocess/KIBA/README.md) |
| Run five Davis replicates | [training.sh](./training.sh) uses replicates 0–4 and inherits the configured epoch count. |
| Explore cold splits | [Cold.sh](./Cold.sh) uses the flag `--use-cold-spilt` as spelled in the parser. |
| Compare model components | [Ablation.sh](./Ablation.sh) · [Ablation_module.sh](./Ablation_module.sh) |
| Inspect attention weights | In [interaction_weight.py](./interaction_weight.py), set `best_model_file` to your trained checkpoint. |

</details>

## Citation

Long Zhao, Hongmei Wang and Shaoping Shi. **[PocketDTA: an advanced multimodal architecture for enhanced prediction of drug-target affinity from 3D structural data of target binding pockets](https://doi.org/10.1093/bioinformatics/btae594)**. *Bioinformatics*, 40(10), btae594, 2024.

<details>
<summary><strong>BibTeX</strong></summary>

```bibtex
@article{zhao2024pocketdta,
  author  = {Zhao, Long and Wang, Hongmei and Shi, Shaoping},
  title   = {{PocketDTA}: an advanced multimodal architecture for enhanced
             prediction of drug-target affinity from {3D} structural data
             of target binding pockets},
  journal = {Bioinformatics},
  year    = {2024},
  volume  = {40},
  number  = {10},
  pages   = {btae594},
  doi     = {10.1093/bioinformatics/btae594}
}
```

</details>

[MIT License](./LICENSE) &nbsp;·&nbsp; **Related work** · [MDDTA](https://github.com/ZhaoLongSYSU/MDDTA) learns from molecular dynamics ensembles.
