# How to run Notebook 2 on the IE cluster

## 1. Purpose

This guide tells you how to run `02_single_specialists_on_multilabel_groups.ipynb` on the IE GPU cluster.
The cluster uses Slurm, a job scheduler. You send a job script to Slurm, and Slurm runs it on a free GPU.

## 2. What you need

* Your own account on the IE cluster with SSH access. Cluster accounts are personal: do not share a login.
* About 60 GB of free disk space for the images.
* This project folder, with these items:
  * `docs/` with the three CSV files and `all_xray_checkpoints/` (18 specialist files).
  * `outputs/selected_groups_for_eval.csv` (from Notebook 1).
  * `specialist_utils.py`, the notebook, `requirements.txt` and `cluster/`.

Values in angle brackets, for example `<user>`, are placeholders. Replace them with your values.

## 3. Procedure

### 3.0 Set the SSH shortcut on your Mac (one time only)

The cluster login node `rust` is behind the gateway `ssh.iesci.tech`. The shortcut below connects through the gateway in one command.

1. Open a terminal on your Mac.
2. Add the shortcut to `~/.ssh/config`:

```bash
printf '\nHost rust\n    HostName 10.205.20.10\n    User <user>\n    ProxyJump <user>@ssh.iesci.tech\n' >> ~/.ssh/config
```

3. Connect once to test the shortcut. Type the password two times (gateway, then `rust`):

```bash
ssh rust
```

4. Type `exit` to go back to your Mac.

### 3.1 Copy the project to the cluster

1. Open a terminal on your Mac.
2. Go to the folder that contains the project folder.
3. Copy the project folder to the cluster:

```bash
rsync -av --exclude "__pycache__" "Final project - specialists on multilabel groups/" rust:~/xray_project/
```

4. Connect to the cluster:

```bash
ssh rust
```

### 3.2 Install the Python environment (one time only)

1. Make a virtual environment:

```bash
python3 -m venv ~/venvs/xray
```

2. Activate the environment:

```bash
source ~/venvs/xray/bin/activate
```

3. Install the packages:

```bash
pip install -r ~/xray_project/requirements.txt
```

### 3.3 Download the images (one time only)

If a team member already has the images and the environment in a readable folder, skip steps 3.2 and 3.3. Add `VENV=<environment folder>,DATA_DIR=<image folder>` to the `--export=ALL` list of each `sbatch` command below.

The download is approximately 56 GB. It takes 30 minutes to 2 hours. It does not use a GPU.

1. Go to the project folder and make the log folder:

```bash
cd ~/xray_project && mkdir -p logs
```

2. Send the download job:

```bash
sbatch cluster/download_images.slurm
```

3. Monitor the job until it disappears from the list:

```bash
squeue -u $USER
```

4. Read the end of the log. Make sure that it shows "Done":

```bash
tail logs/xray-download-*.out
```

Note: If your home folder is too small, set a different folder: `sbatch --export=ALL,DATA_DIR=<folder> cluster/download_images.slurm`. Use the same `DATA_DIR` in step 3.5.

### 3.4 Run a test job

The test job runs the full notebook on approximately 50 images. It takes approximately 5 minutes.

1. Send the test job:

```bash
sbatch --export=ALL,NB2_TEST_MODE=1 cluster/run_nb2.slurm
```

2. When the job ends, read the log:

```bash
tail -30 logs/xray-nb2-*.out
```

3. Make sure that the log shows "Finished" and no "Error".
4. Make sure that `outputs/nb2_test/` contains the files `predictions.csv` and `03_warning_vs_full_detection.png`.

### 3.5 Run the full job

The full job processes approximately 35,000 images. It takes approximately 12 minutes on one GPU.
The job asks for an RTX 6000 Ada GPU, because PyTorch in our environment finds no driver on the Blackwell GPUs.
If you changed the model code after an earlier run, delete `outputs/nb2/chunks_sanity/` and `outputs/nb2/chunks_main/` first.

1. Send the full job:

```bash
sbatch cluster/run_nb2.slurm
```

2. Monitor the progress. Each line shows one parquet shard:

```bash
tail -f logs/xray-nb2-<job-id>.out
```

3. If the job stops before the end, send the same command again. The job skips the shards that are complete.

### 3.6 Check the result of Step 3 (reload check)

1. Open `outputs/nb2/reload_auc_check.json`.
2. Read the value `mean_abs_auc_gap`.
3. If the value is 0.03 or less, the reloaded specialists agree with their saved ROC-AUC.
4. If the value is more than 0.03, tell the team. Report it as a limitation in the report.

### 3.7 Copy the results to your Mac

1. Open a terminal on your Mac.
2. Copy the results and the executed notebook:

```bash
rsync -av rust:~/xray_project/outputs/nb2 "Final project - specialists on multilabel groups/outputs/"
```

```bash
rsync -av rust:~/xray_project/02_single_specialists_on_multilabel_groups.ipynb "Final project - specialists on multilabel groups/"
```

## 4. Troubleshooting

| Problem | Cause | Action |
|---|---|---|
| `sbatch: error: invalid partition` | The cluster needs a partition name. | Remove the `#` before `#SBATCH --partition` in the job script. Write the partition name. |
| `hf: command not found` | Old version of `huggingface_hub`. | Replace `hf download` with `huggingface-cli download` in `cluster/download_images.slurm`. |
| `No parquet files found` | The image folder is incorrect. | Make sure that `DATA_DIR` is the same in the download job and in the notebook job. |
| `original_index does not match` | The image order is different from the master table. | Stop. Do not use the results. Tell the team. |
| The job stops at the time limit | The job needs more time. | Send the job again. It continues from the last complete shard. |
