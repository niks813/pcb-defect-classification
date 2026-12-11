# Dataset Attribution and Licence

## Dataset

**Name:** PCB-IND

**Version:** PCB-IND v4

**DOI:** https://doi.org/10.5281/zenodo.19723114

**Original publication:**  
https://www.nature.com/articles/s41597-026-07684-4

**Official repository:**  
https://github.com/gnmtdt/PCB-IND

## Licence

The original dataset publication identifies the dataset as licensed under the Creative Commons Attribution 4.0 International licence (CC BY 4.0).

Licence information:

https://creativecommons.org/licenses/by/4.0/

The licence permits sharing and adaptation, including commercial use, provided the applicable attribution and licence conditions are followed.

## Attribution

This project uses the PCB-IND dataset.

Dataset creators and publication authors should receive appropriate credit in accordance with the original publication and CC BY 4.0 requirements.

The original dataset is not included in this GitHub repository. Users must obtain it from the official dataset source and follow its licence terms.

## Dataset Modifications

This project processes the original PCB-IND dataset by:

- Using the original COCO bounding-box annotations.
- Extracting individual defect-region image crops (ROIs).
- Creating two ROI padding variants: padding_10 and padding_25.
- Applying image resizing and normalization during model preprocessing.

The original dataset splits are preserved.
The raw dataset, generated ROI crops, and model artifacts are not included in this repository.

## Disclaimer

This is an independent educational and portfolio project. It is not an official PCB-IND project and is not affiliated with or endorsed by the dataset creators.