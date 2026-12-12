# Dataset Attribution and Licence

## Dataset

**Name:** PCB-IND

**Version:** PCB-IND v4

**DOI:** https://doi.org/10.5281/zenodo.19723114

**Original publication:**  
https://www.nature.com/articles/s41597-026-07684-4

**Suggested citation:**

Yan, H., Yu, X., Ma, B., Zhang, H., Liu, Y., Huang, G., Xie, S.,
Li, J., & Li, Q. (2026). Industrial printed circuit board surface
defect dataset for object detection. *Scientific Data*.
https://doi.org/10.1038/s41597-026-07684-4

**Official repository:**  
https://github.com/gnmtdt/PCB-IND

## Licence

The PCB-IND v4 dataset release is distributed under the
Creative Commons Attribution 4.0 International licence (CC BY 4.0).

Licence information:

https://creativecommons.org/licenses/by/4.0/

The dataset licence permits sharing and adaptation, including
commercial use, provided the applicable attribution and licence
conditions are followed.

The accompanying research publication has its own licence.
The CC BY 4.0 statement above refers specifically to the dataset
release, not automatically to the publication.

## Attribution

This project uses the PCB-IND dataset.

Dataset creators and publication authors should receive appropriate credit in accordance with the original publication and CC BY 4.0 requirements.

The original dataset is not included in this GitHub repository. Users must obtain it from the official dataset source and follow its licence terms.

## Dataset Modifications

This project uses the original PCB-IND v4 images and COCO bounding-box
annotations to create a derived ROI classification dataset.

The processing includes:

- Using the original COCO bounding-box annotations.
- Extracting individual defect-region image crops (ROIs).
- Creating two ROI padding variants: `padding_10` and `padding_25`.
- Resizing images to 224 x 224 pixels during model preprocessing.
- Applying ImageNet normalization during model preprocessing.

The original train, validation, and test partitions are preserved.

The original dataset, generated ROI crops, and model artifacts are
not included in this repository.

## Disclaimer

This is an independent educational and portfolio project. It is not an official PCB-IND project and is not affiliated with or endorsed by the dataset creators.