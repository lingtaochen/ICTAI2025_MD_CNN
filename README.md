# Automatic Molecular Dynamics Simulation with Binding Affinity Prediction Using Deep Learning

Code and saved results for the ICTAI 2025 paper by Lingtao Chen, Kazi Fahim Ahmad Nasif, Ming Yang, Shuteng Niu, Bobin Deng, and Yixin Xie. The workflow uses OpenMM for molecular dynamics and a CNN that takes a 3D voxel grid, a contact map, and a distance map. The case study uses the human urate transporter GLUT9. [Paper](https://doi.org/10.1109/ICTAI66417.2025.00045) · [PDB entry 8Y65](https://www.rcsb.org/structure/8Y65)

## Choose a workflow

| Goal | What to use |
| --- | --- |
| Predict affinity for one structure | The [V1 quick start](#quick-start-with-v1), an included trajectory frame, and the pretrained weights |
| Train or evaluate the CNN | `V1`–`V3` training and testing notebooks, [affinity labels](data/kd_results.csv), and PDBbind v2020 structures |
| Redraw the 8Y65 predictions from Figure 5 | [Saved predictions for all three models](results/figure5) |
| Set up or run an OpenMM simulation | [8Y65 inputs and simulation scripts](simulation_8y65) in a separate OpenMM environment |

## CNN environment

Use Python **3.10.14** for the recorded HPC setup. A saved V1 run used TensorFlow **2.15.1**, Keras **2.15.0**, CUDA **12.2**, and cuDNN **8.9.4** on an NVIDIA A100. [`requirements.txt`](requirements.txt) pins the recorded Python packages. On Linux x86-64, the TensorFlow CUDA extra installs the matching runtime libraries. GPU use also requires a compatible NVIDIA driver. [TensorFlow installation guide](https://www.tensorflow.org/install/pip)

From the repository root, create an environment and install the requirements.

```bash
python3.10 -m venv ../ictai2025-cnn-venv
source ../ictai2025-cnn-venv/bin/activate
python -m pip install -r requirements.txt
```

For the notebooks, select this environment's kernel in Jupyter. Register it with `python -m ipykernel install --user --name ictai2025-cnn --display-name "ICTAI 2025 CNN"` if needed. The package pins are based on the saved HPC run. A fresh installation on the current HPC GPU stack has yet to be validated.

## Quick start with V1

Run this from the repository root after installing the CNN requirements. It uses the first archived 8Y65 trajectory frame and runs on CPU without the PDBbind dataset. V1 should predict a pKd of approximately **6.84** for this frame. The corresponding prediction is in the [V1 Figure 5 CSV](results/figure5/my_predictions_o1.csv).

```bash
python - <<'PY'
from tempfile import TemporaryDirectory

import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")

from function_file import ProteinStructureProcessor

with TemporaryDirectory() as cache:
    processor = ProteinStructureProcessor("examples/8y65", "data/kd_results.csv", cache_folder=cache)
    voxel, contact, distance, _ = processor.process_protein_with_smart_truncation(
        "output_0", max_residues=1000, grid_size=32, map_size=64
    )

features = {
    "voxel_grid": np.asarray(voxel, dtype=np.float32)[None, ...],
    "contact_map": np.asarray(contact, dtype=np.float32)[None, ..., None],
    "distance_map": np.asarray(distance, dtype=np.float32)[None, ..., None],
}
model = tf.keras.models.load_model("model/protein_3dcnn_pkd_model_o1.h5", compile=False)
pkd = float(model(features, training=False).numpy()[0, 0])
kd = 10.0 ** -pkd
delta_g = 0.0019858775 * 298.15 * np.log(kd)
print(f"pKd = {pkd:.4f}")
print(f"Kd = {kd:.3e} M")
print(f"Predicted ΔG = {delta_g:.4f} kcal/mol")
PY
```

The CNN predicts pKd. The code derives Kd and ΔG at 25 °C. For the 8Y65 trajectory, the paper uses the model-derived ΔG to compare frames qualitatively.

## Training and evaluation

| Model | Voxel grid | Contact and distance maps | Training notebook | Evaluation notebook | Weights |
| --- | ---: | ---: | --- | --- | --- |
| V1 (light) | 32³ | 64 × 64 | [V1 training](V1_training.ipynb) | [V1 testing](V1_testing.ipynb) | [V1 weights](model/protein_3dcnn_pkd_model_o1.h5) |
| V2 (moderate) | 64³ | 128 × 128 | [V2 training](V2_training.ipynb) | [V2 testing](V2_testing.ipynb) | [V2 weights](model/protein_3dcnn_pkd_model_o2.h5) |
| V3 (heavy) | 64³ | 512 × 512 | [V3 training](V3_training.ipynb) | [V3 testing](V3_testing.ipynb) | [V3 weights](model/protein_3dcnn_pkd_model_o3.h5) |

1. Use the original PDBbind v2020 protein–protein structures for the benchmark. [PDBbind+](https://www.pdbbind-plus.org.cn/download) lists v2020.R1, which uses reprocessed structures. Place the original v2020 files under `all_PDB_2/pdb_folder/` as `<pdb_id>.ent.pdb` or `<pdb_id>.pdb`. The [included CSV](data/kd_results.csv) lists the 2,588 required structure IDs and their affinity labels.
2. Use the included CSV as supplied to preserve the original ordering. To rebuild it, obtain `INDEX_general_PP.2020` from the same PDBbind release, place it in `data/`, and run the [label-processing notebook](data/process_INDEX_general_PP2020.ipynb) with `data/` as its working directory.
3. Run the model notebook from the repository root. Remove the archived `CUDA_VISIBLE_DEVICES` assignments from the notebook and [`function_file.py`](function_file.py) if your HPC scheduler already sets the device mask. Use a distinct preprocessing cache directory for each model during training because the voxel and map dimensions differ. Training writes to the corresponding model file, so use a separate checkout if you want to preserve the supplied weights.
4. To evaluate the included weights, run the first code cell of the corresponding testing notebook through the `run_testing(...)` call. Omit the subsequent trajectory example unless you have populated `extra_test/` with the trajectory frames. The benchmark uses an 80/10/10 train/validation/test split with `random_state=42` and 259 held-out structures. For real inference, use the quick start or the first testing cell's `run_prediction(...)` function with an explicit directory of PDB files. Later demo cells can generate mock inputs when files are missing.

The [V1 metrics](results/table2/v1_test_metrics_summary.csv) and [per-structure predictions](results/table2/v1_test_results_detailed.csv) are included. V2 metrics appear in the saved [evaluation notebook](V2_testing.ipynb). For the published V3 metrics, see Table II of the paper. [Paper](https://doi.org/10.1109/ICTAI66417.2025.00045)

## Redraw Figure 5

The [three CSVs](results/figure5) store 1,000 frame predictions per model, sampled every 100,000 integration steps at 2 fs per step. `Predicted_DeltaG_kcal_mol` is the per-frame estimate and `DeltaG_MA` is the trailing 50-frame moving average. The archived notebooks sort filenames as strings, so the saved moving averages follow that order. The plot below uses the original CSV row order to reproduce the saved curves. For chronological analysis, sort by the numeric step in `PDB_ID` and recompute the moving average. The full frame series stays in the research archive.

```bash
MPLBACKEND=Agg python - <<'PY'
import matplotlib.pyplot as plt
import pandas as pd

fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True, layout="constrained")
for version, ax in enumerate(axes, start=1):
    data = pd.read_csv(f"results/figure5/my_predictions_o{version}.csv")
    frame = data.index
    ax.plot(frame, data["Predicted_DeltaG_kcal_mol"], alpha=0.4, label="Per frame")
    ax.plot(frame, data["DeltaG_MA"], label="50-frame average")
    ax.set(title=f"V{version}", xlabel="Archived frame index")
axes[0].set_ylabel("Predicted ΔG (kcal/mol)")
axes[0].legend()
fig.savefig("figure5_8y65.png", dpi=200)
PY
```

## OpenMM simulation

The original 8Y65 structures report OpenMM 8.2. The later HPC environment `openmm2` passed the OpenMM CUDA force test and ran a short 8Y65 integration. It used Python **3.12.12**, OpenMM **8.2.0**, CUDA toolkit **11.8.0**, and PDBFixer **1.12.0**. MDAnalysis **2.10.0** was installed for trajectory handling. On a Linux NVIDIA GPU node, use a separate Conda or Mamba environment with these versions. [OpenMM 8.2 installation guide](https://docs.openmm.org/8.2.0/userguide/application/01_getting_started.html#installing-openmm)

```bash
mamba create -n ictai2025-openmm -c conda-forge \
  python=3.12.12 openmm=8.2.0 cudatoolkit=11.8.0 pdbfixer=1.12 \
  mdanalysis=2.10.0 ipykernel
mamba run -n ictai2025-openmm python -m openmm.testInstallation
```

- The [raw PDB](simulation_8y65/8y65.pdb) and [prepared simulation input](simulation_8y65/filtered_8y65_fixed_with_box.pdb) are included. To redo preparation, run [`fixer.py`](simulation_8y65/fixer.py) on a GPU compute node, then run [`extract_atom.ipynb`](simulation_8y65/extract_atom.ipynb), both with `simulation_8y65/` as the working directory.
- For a new simulation, use [`test2_200ns.py`](simulation_8y65/test2_200ns.py) with the prepared PDB in a clean working directory. Set its CUDA `DeviceIndex` to match your allocation (use `0` for one visible GPU). Set the final `steps` and `report_interval` values for your run before launching it. The checked-in configuration specifies 100 million steps and a 1-million-step frame interval. It automatically resumes from checkpoints it finds in its output folder.
- To combine chunks from a new simulation, run [`process_dcd_files.py`](simulation_8y65/process_dcd_files.py) in the same working directory after the run. Keep the prepared PDB in the working directory and the `output_<step>.dcd` chunks under `output_dcd_files/8y65_200ns/`. Run it once per set of chunks to keep the generated combined DCD out of its inputs.
- The original analysis files for Figures 3–4 are currently unavailable. The Figure 5 CSVs come from the paper's 100,000-step frame series.

## Citation

```bibtex
@inproceedings{chen2025automatic,
  title={Automatic Molecular Dynamics Simulation with Binding Affinity Prediction Using Deep Learning},
  author={Chen, Lingtao and Nasif, Kazi Fahim Ahmad and Yang, Ming and Niu, Shuteng and Deng, Bobin and Xie, Yixin},
  booktitle={2025 IEEE 37th International Conference on Tools with Artificial Intelligence (ICTAI)},
  pages={292--298},
  year={2025},
  organization={IEEE},
  doi={10.1109/ICTAI66417.2025.00045}
}
```

## License

The repository code is under the [MIT License](LICENSE). The original 8Y65 coordinates are from the [Worldwide Protein Data Bank](https://doi.org/10.2210/pdb8Y65/pdb). Obtain the full PDBbind dataset from [PDBbind](https://www.pdbbind-plus.org.cn/) under its distribution terms.
