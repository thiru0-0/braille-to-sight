# Dataset Information

## Source

- **Platform**: Roboflow Universe
- **Project**: Braille Detection V2
- **Workspace**: braille-jjezl
- **Version**: 1
- **URL**: https://universe.roboflow.com/braille-jjezl/braille-detection-v2-xpwue/dataset/1
- **License**: CC BY 4.0

## Dataset Statistics

| Split | Images |
|---|---|
| Train | ~1,059 |
| Validation | ~132 |
| Test | ~133 |
| **Total** | **1,324** |

## Classes (26)

A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z

## Annotation Format

YOLOv8 format (`.txt` files with normalized bounding box coordinates):
```
<class_id> <x_center> <y_center> <width> <height>
```

## Preprocessing (applied by Roboflow before export)

- Auto-orientation of pixel data (with EXIF-orientation stripping)
- Resize to 640×640 (stretch)
- No image augmentation was applied

## Directory Structure

```
Braille Detection V2.v1i.yolov8/
├── data.yaml           # Dataset configuration
├── train/
│   ├── images/         # ~1,059 training images
│   └── labels/         # Corresponding YOLO label files
├── valid/
│   ├── images/         # ~132 validation images
│   └── labels/
└── test/
    ├── images/         # ~133 test images
    └── labels/
```

## Citation

If using this dataset, please cite the original source on Roboflow Universe and comply with the CC BY 4.0 license terms.
