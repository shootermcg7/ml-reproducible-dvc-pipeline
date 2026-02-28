Reproducing the Pipeline



This project implements a fully reproducible ML pipeline using DVC to train and evaluate a Titanic survival classifier.



The pipeline stages are:



preprocess → train → evaluate



All artifacts are generated deterministically from version-controlled code, data, and parameters.



1\. Prerequisites



Python 3.13+



Git



PowerShell (Windows) or Bash (Mac/Linux)



All Python dependencies are listed in requirements.txt.



2\. Setup



Clone the repository:



git clone <repo-url>

cd ml-system



Create and activate a virtual environment:



Windows

python -m venv .venv

.venv\\Scripts\\activate

Mac/Linux

python -m venv .venv

source .venv/bin/activate



Install dependencies:



pip install -r requirements.txt

3\. Run the Full Pipeline



Execute:



dvc repro



This will:



Preprocess raw data



Train the model



Evaluate the model



If nothing has changed, DVC will skip stages automatically.



4\. View Evaluation Metrics

dvc metrics show



Expected output (approximate):



{

&nbsp; "accuracy": 0.83,

&nbsp; "precision": 0.81,

&nbsp; "recall": 0.74,

&nbsp; "f1": 0.77,

&nbsp; "n\_test": 179

}

