# EDAP30 Lab 3 submission

## Important: please change device to the other than "mps" if not train in macbook

This package contains a minimal, reproducible solution structure for:

- Part 1: Transfer learning flower classification
- Part 2: LSGAN for FashionMNIST

Run order:

```bash
# Part 1
python create_splits.py -i flowers/ -o flower-splits/
python part1_transfer_flowers.py --data flower-splits --epochs 8 --arch resnet18 --augment 0 --out runs/flowers_resnet18_noaug
python part1_transfer_flowers.py --data flower-splits --epochs 8 --arch resnet18 --augment 1 --out runs/flowers_resnet18_aug
python part1_transfer_flowers.py --data flower-splits --epochs 8 --arch mobilenet_v3_small --augment 1 --out runs/flowers_mobilenet_aug

# Part 2
python part2_lsgan_fashionmnist.py --epochs 20 --out runs/lsgan_fashionmnist
```

Expected outputs:
- CSV training history
- PNG curves
- model checkpoints/weights
- generated image grids