# Data

Neither dataset may be uploaded to this repository. `data/` is listed in `.gitignore`.

## BraTS 2020

1. Create an account on the [CBICA Image Processing Portal](https://ipp.cbica.upenn.edu/) and request the data under "BraTS'20: Data Request". The steps are on the [registration page](https://www.med.upenn.edu/cbica/brats2020/registration.html). Accounts are approved by hand.
2. Download the **training** data and extract it into `data/`. The folder must contain `name_mapping.csv`, which holds the grade of every patient.

The official validation set has no public segmentations or grades and is not used.

## UCSF-PDGM

1. Open the [UCSF-PDGM page](https://www.cancerimagingarchive.net/collection/ucsf-pdgm/) of The Cancer Imaging Archive.
2. Download the NIfTI images of version 5 (about 142 GB, with the IBM Aspera plugin) and `UCSF-PDGM-metadata_v5.csv`, and put both into `data/`.

Version 5 has 501 examinations of 495 patients. The six follow-up examinations (folders with `_FU` in their name) are skipped.

## Folder layout

The loaders search `data/` recursively, so the names of the outer folders do not matter.

```
data/
  MICCAI_BraTS2020_TrainingData/
    name_mapping.csv
    BraTS20_Training_001/
      BraTS20_Training_001_t1.nii.gz
      BraTS20_Training_001_t1ce.nii.gz
      BraTS20_Training_001_t2.nii.gz
      BraTS20_Training_001_flair.nii.gz
      BraTS20_Training_001_seg.nii.gz
    ...
  UCSF-PDGM/
    UCSF-PDGM-metadata_v5.csv
    UCSF-PDGM-0004_nifti/
      UCSF-PDGM-0004_T1.nii.gz
      UCSF-PDGM-0004_T1c.nii.gz
      UCSF-PDGM-0004_T2.nii.gz
      UCSF-PDGM-0004_FLAIR.nii.gz
      UCSF-PDGM-0004_tumor_segmentation.nii.gz
    ...
```

Files may end in `.nii` or `.nii.gz`. The other UCSF-PDGM files (diffusion, perfusion, bias-corrected images) are not needed.

`scripts.train` prints the number of patients in each set. With the complete datasets these are:

| Set | Patients | High grade | Low grade |
|---|---|---|---|
| train | 220 | 174 | 46 |
| val | 30 | 24 | 6 |
| cal | 45 | 36 | 9 |
| test | 74 | 59 | 15 |
| external | 495 | 396 | 99 |

## References

Please cite these sources and follow their terms of use. UCSF-PDGM is released under CC BY 4.0.

- Menze BH, et al. The multimodal brain tumor image segmentation benchmark (BRATS). *IEEE Transactions on Medical Imaging* 2015;34(10):1993-2024. doi:10.1109/TMI.2014.2377694
- Bakas S, et al. Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features. *Scientific Data* 2017;4:170117. doi:10.1038/sdata.2017.117
- Bakas S, et al. Identifying the best machine learning algorithms for brain tumor segmentation, progression assessment, and overall survival prediction in the BRATS challenge. 2018. arXiv:1811.02629
- Calabrese E, et al. The University of California San Francisco preoperative diffuse glioma MRI dataset. *Radiology: Artificial Intelligence* 2022;4(6):e220058. doi:10.1148/ryai.220058
- UCSF-PDGM version 5, The Cancer Imaging Archive. doi:10.7937/tcia.bdgf-8v37
- Clark K, et al. The Cancer Imaging Archive (TCIA): maintaining and operating a public information repository. *Journal of Digital Imaging* 2013;26(6):1045-1057. doi:10.1007/s10278-013-9622-7
