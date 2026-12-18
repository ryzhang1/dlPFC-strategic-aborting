# dlPFC in strategic trial aborting

This project investigates how intelligent systems learn when
to abandon an unpromising opportunity and pursue a better one.
We develop computational models to understand the neural
mechanisms underlying this decision-making strategy.

See the [published paper](https://doi.org/10.1038/s41467-026-74783-6)

**Software version:** v1.0.1

**License:** [Apache-2.0](LICENSE)

**Archived software:** [Zenodo](https://doi.org/10.5281/zenodo.25396537)

**Research data:** [Zenodo](https://zenodo.org/records/18500514)

**Metadata and citation:** See [codemeta.json](codemeta.json)
and [CITATION.cff](CITATION.cff).


All the codes have been tested on Windows machines with Anaconda and CUDA-capable GPUs. The following instructions allow users to run codes in this repo based on the Windows+CUDA GPU system that has been used. However, in general, MacOS or Linux machines, with or without GPUs, should also work with slight modifications in the setup.

## Setup

Follow these steps to set up the project:

### Download Repository
1. Clone or download this repository.
2. Navigate to the main project folder; it should contain two subfolders: `analysis` and `model`.

### Download Data
1. Download data `data.zip` from [zenodo](https://zenodo.org/records/18500514).
2. Unzip the downloaded data and move the `data` folder into the project's main folder.
3. Confirm that your project's folder now contains three subfolders: `analysis`, `model`, and `data`.
4. Inside the `data` folder, you should find three subfolders: `agents`, `agents_no_curriculum`, and `analysis_data`.

### Set up the Python environment
1. Download and install the [Anaconda distribution](https://www.anaconda.com/download).
2. Once Anaconda is installed, activate the Anaconda Prompt. For Windows, click Start, search for Anaconda Prompt, and open it.
3. Create a new conda environment with Python 3.8.8. You can name it whatever you like; for example, `model_dlpfc`. Enter the following command:
   ```bash
   conda create -n model_dlpfc python=3.8.8
   ```
4. Activate the created environment. If the name is `model_dlpfc`, enter:
   ```bash
   conda activate model_dlpfc
   ```
5. Install Jupyter by entering:
   ```bash
   conda install anaconda::jupyter=1.0.0
   ```
6. Install PyTorch based on your system:
   - For Windows/Linux users with a CUDA GPU:
      ```bash
      conda install pytorch==1.10.0 torchvision==0.11.0 torchaudio==0.10.0 cudatoolkit=11.3 -c pytorch -c conda-forge
      ```
   - For Windows/Linux users without a CUDA GPU:
      ```bash
      conda install pytorch==1.10.0 torchvision==0.11.0 torchaudio==0.10.0 cpuonly -c pytorch
      ```
   - For OSX users:
      ```bash
      conda install pytorch==1.10.0 torchvision==0.11.0 torchaudio==0.10.0 -c pytorch
      ```
7. Install scikit-learn with the command:
    ```bash
    conda install anaconda::scikit-learn=0.24.1
    ```
8. Install pandas using:
    ```bash
    conda install anaconda::pandas=1.2.4
    ```
9. Install Matplotlib with:
    ```bash
    conda install conda-forge::matplotlib=3.5.3
    ```
10. Install scipy by entering:
    ```bash
    conda install scipy=1.10.1
    ```

## Code running
After completing the setup process, follow the steps below to run the code.
1. Open a new Anaconda Prompt.
   
2. Activate the created environment where all dependent Python libraries are installed by entering the following command:
   ```bash
   conda activate model_dlpfc
   ```
   Replace `model_dlpfc` with the actual name of your environment if it's different.
   
3. Once the environment is activated, start Jupyter Notebook by entering the following command:
   ```bash
   jupyter notebook
   ```
   This will open a new window in your default browser. Navigate to the project folder that you downloaded earlier.

## Analysis code

### Code

All analysis results presented in the paper can be exactly reproduced by running the analysis code in the `analysis` folder. This folder contains 3 notebook files with the extension `.ipynb` for executing all analyses and creating the figures presented in the paper. Additionally, there is a Python file called `my_utils.py`, which contains customized utility functions used in the notebooks.

To reproduce all analysis figure panels in the paper, open an analysis notebook and run it sequentially for each cell. Within each notebook, we have denoted which specific panel in the paper each generated figure corresponds to.

### Data

Many analyses require evaluating models across multiple random seeds, which can be time-consuming. Therefore, the model execution and saving code in the notebooks is commented out by default, though users may run it if desired. Precomputed results are stored in `data/analysis_data` and are loaded automatically for analysis and plotting.

The folders `data/agents_no_curriculum` and `data/agents` contain training data. The former includes agents trained with the default setup, while the latter includes agents trained using a two-stage procedure (episodic pre-training with a horizon of one trial, followed by continuous training that accounts for future trials; see the paper for details). Performance evaluation results for all checkpoints are saved as `.csv` files in each leaf folder.

To reduce download size, only final training checkpoints are included. These are stored in `data/agents_no_curriculum` and are sufficient for running the analysis notebooks.

## Agent training code

### Notebook files

The `model` folder contains notebooks for training agents. We use two types of training in the paper: (1) default training and (2) two-stage training. Default training requires running `training_no_curriculum.ipynb`. Two-stage training requires first running `training_episodic.ipynb`, followed by `training_infinite.ipynb`, which loads the final checkpoint from the first stage. An error will occur if the checkpoint from the first stage does not exist.

### Python files

The `model` folder also contains other Python files (.py) that are imported by the notebooks. Specifically, `Actor_holistic.py`, `Actor_novalue.py`, and `Actor.py` correspond to Actors 1, 2, and 3 in the paper, respectively. `Critic.py` defines the critic architecture. The agent is defined in `Agent_LSTM.py`, and the task environment is defined in `Environment.py`.

### Training parameters

There is a subfolder, `model/config`, which contains a file named `config.py`. This file defines default values for many hyperparameters.

The hyperparameters varied in the paper can be set in the training notebooks. For `training_no_curriculum.ipynb`, users can choose the actor architecture through the variable `actors` by setting `actors = ['Actor_holistic']`, `['Actor_novalue']` or `['Actor']`. Users can also specify other parameters, such as random seeds (`seeds`), total training trials (`TOTAL_EPISODE`), and the root folder path for saving agent checkpoints (`folder_path`).

For the two-stage training notebooks, `training_episodic.ipynb` and `training_infinite.ipynb`, the paper only uses `actors = ['Actor']`. In ` training_infinite.ipynb`, users can specify which modules to freeze by setting the boolean variables `freeze_RNN` and `freeze_actor`.

### Checkpoints saving

During training, agent checkpoints are automatically saved in the root folder path, with the default location being `agents_temp`. The saved checkpoints in each path include files with the `.pth.tar` extension, along with a `.pkl` file that stores the hyperparameters for the training run.

All files in the same path share the same name with a format of `%Y%m%d-%H%M%S`. Users should ensure each path has only one training run, i.e., there cannot be more than one `.csv` or `.pkl` file in the same directory. 

Users can refer to `data/agents_no_curriculum` and `data/agents` for examples of the folder structure used to store agent checkpoints.

### Checkpoints evaluation

After training, `model/validation.ipynb` should be run. In this notebook, users can define parameters for evaluating each run's all checkpoints. Users should specify the root folder for checkpoints, the agent architecture, and the random seed in order to locate the checkpoints for the specific agent being evaluated.

The evaluation `.csv` file has the same format as the `.pkl` file for each training seed and is saved in the same folder.

## Analysis code with newly trained agents

The analysis notebooks in the `analysis` folder require both the trained agent checkpoints and the corresponding evaluation data. By default, these notebooks load downloaded checkpoints and evaluation data from `data/agents_no_curriculum` and `data/agents`. If users want to run the analysis notebooks with newly trained agents, they should update the paths in the analysis notebooks to `agents_temp/agents_no_curriculum` and `agents_temp/agents` so that the newly trained agents can be located.

## Reproducibility

It is known for PyTorch that 
> Completely reproducible results are not guaranteed across PyTorch releases, individual commits, or different platforms. Furthermore, results may not be reproducible between CPU and GPU executions, even when using identical seeds (https://pytorch.org/docs/stable/notes/randomness.html#reproducibility).

In all code implementations, we consistently set random seeds to ensure reproducibility in the presence of randomness. By testing on two Windows machines, each equipped with a CUDA GPU, we found that using the same random seeds leads to exactly the same outcomes for model evaluation. Therefore, all results in the analysis notebooks that only involve model evaluation can be exactly reproduced. However, the outcomes across different machines differ for model training when requiring model update on GPUs. Therefore, training with the same seeds across machines does not result in the exact learned neural weights (see this [discussion](https://discuss.pytorch.org/t/reproducibility-over-different-machines/63047) and this [discussion](https://github.com/pytorch/pytorch/issues/38219)). Nevertheless, the conclusions of the results still hold statistically when averaging across enough random seeds.

**Software version:** v1.0.1
