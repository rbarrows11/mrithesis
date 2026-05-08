[baseline_model_readme_knee_mri.md](https://github.com/user-attachments/files/27533620/baseline_model_readme_knee_mri.md)
# Knee MRI Baseline Classification Model

## Project Overview
This project develops a baseline deep learning pipeline for classification of knee MRI images using DICOM data and a pretrained ResNet-18 convolutional neural network (CNN). The model was trained using physician-annotated labels from the NYU fastMRI / fastMRI+ datasets.

The notebook demonstrates the full workflow for:
- Loading and exploring annotation data
- Reading DICOM MRI images
- Preprocessing MRI slices
- Creating PyTorch datasets and dataloaders
- Training a ResNet-18 classifier
- Evaluating model performance
- Saving trained models and encoders
- Visualizing training performance

This project serves as a baseline framework for future development into more advanced multi-label and series-level MRI classification systems.

---

# Dataset Information

## Dataset Sources
- NYU fastMRI Dataset
- fastMRI+ physician annotations

Dataset Website:
https://fastmri.med.nyu.edu/

## Data Used
The project uses:
- DICOM knee MRI images
- Annotation labels stored in `dicomdiagnoses.pkl`

Example pathology labels include:
- Meniscus Tear
- Cartilage Defect
- Joint Effusion
- Bone Contusion
- Ligament Injury

---

# File Structure

```bash
project/
│
├── baselinemodel.ipynb
├── dicomdiagnoses.pkl
├── sample_dicoms/
│   └── knee_mri_clinical_seq/
│
├── knee_mri_resnet_model.pth
├── label_encoder.pkl
│
└── README.md
```

---

# Environment Setup

## Recommended Python Version
Python 3.10+

## Required Libraries
Install dependencies using:

```bash
pip install -r requirements.txt
```

Example requirements:

```txt
torch
torchvision
numpy
pandas
matplotlib
scikit-learn
pydicom
Pillow
```

---

# Workflow Overview

## 1. Load Annotation Data
The notebook begins by loading the annotation file:

```python
with open('dicomdiagnoses.pkl', 'rb') as f:
    df = pickle.load(f)
```

This file contains:
- MRI file names
- Pathology labels
- Metadata for each MRI slice

---

## 2. Locate DICOM Files
A helper function recursively searches the dataset directory to locate DICOM files.

```python
def find_dicom_file(base_path, filename):
```

This allows the notebook to connect annotation labels with their corresponding MRI images.

---

## 3. Read MRI Images
MRI slices are loaded using `pydicom`:

```python
dcm = pydicom.dcmread(found_path)
pixel_array = dcm.pixel_array
```

The DICOM images are converted into NumPy pixel arrays for preprocessing and training.

---

## 4. Dataset Creation
The notebook loads MRI pixel arrays and corresponding labels into Python lists.

Example:

```python
study_series.append(pixel_array)
labels.append(label)
```

The project currently loads a subset of samples:

```python
num_samples = 600
```

---

## 5. Label Encoding
Text labels are converted into numerical class labels using Scikit-learn:

```python
label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(labels)
```

---

## 6. Train / Validation / Test Split
The dataset is split into:
- 70% Training
- 15% Validation
- 15% Testing

using:

```python
train_test_split()
```

---

## 7. PyTorch Dataset Class
A custom PyTorch dataset class is used to handle MRI image loading and transformations.

```python
class PixelArrayDataset(Dataset):
```

The dataset:
- Normalizes MRI images
- Converts grayscale images to RGB format
- Applies resizing and tensor conversion

---

## 8. Model Architecture
The model uses a pretrained ResNet-18 architecture from torchvision.

```python
models.resnet18(pretrained=True)
```

The final fully connected layer is replaced to match the number of MRI pathology classes.

---

# Training Configuration

## Hyperparameters

```python
batch_size = 4
learning_rate = 0.001
```

## Loss Function

```python
nn.CrossEntropyLoss()
```

## Optimizer

```python
optim.Adam()
```

---

# Training Process

The notebook trains the model using:

```python
train_model(model, train_loader, val_loader)
```

Training includes:
- Forward propagation
- Loss computation
- Backpropagation
- Validation accuracy tracking

---

# Evaluation

Model evaluation is performed using accuracy metrics on:
- Training set
- Validation set
- Test set

Example evaluation function:

```python
def evaluate(model, dataloader):
```

---

# Model Saving

The trained model weights are saved using:

```python
torch.save(model.state_dict(), 'knee_mri_resnet_model.pth')
```

The label encoder is also saved:

```python
pickle.dump(label_encoder, f)
```

This allows future inference without retraining the model.

---

# Visualization

The notebook generates plots showing:
- Training accuracy
- Validation accuracy
- Test accuracy

using Matplotlib.

---

# Running the Notebook

## Step 1
Place the following files in the project directory:

- `dicomdiagnoses.pkl`
- `sample_dicoms/`

## Step 2
Open the notebook:

```bash
jupyter notebook baselinemodel.ipynb
```

## Step 3
Run all notebook cells sequentially.

---

# Outputs

The notebook produces:
- Trained ResNet model (`.pth`)
- Saved label encoder (`.pkl`)
- Accuracy plots
- Model evaluation metrics

---

# Current Limitations

This notebook serves as a baseline implementation and has several limitations:

- Uses a limited subset of MRI slices
- Performs slice-level classification only
- Does not yet incorporate full MRI series context
- Limited preprocessing and augmentation
- Potential class imbalance between injury categories

---

# Future Improvements

Potential future enhancements include:

- Full MRI series-level classification
- Multi-label classification
- Additional MRI views and sequences
- Grad-CAM explainability visualizations
- Improved class balancing techniques
- Advanced architectures such as Vision Transformers

---

# Author

Ramsey Barrows  
United States Military Academy West Point  
Operations Research Major

bibtex
@misc{barrows2026kneemri,
  author = {Ramsey Barrows},
  title = {Baseline Deep Learning Model for Knee MRI Classification},
  year = {2026}
}
```

