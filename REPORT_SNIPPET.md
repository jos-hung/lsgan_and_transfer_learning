# Lab 3 report snippet

## Part 1: Transfer learning
I used pretrained torchvision CNNs as feature extractors/fine-tuned classifiers for the flower dataset. The baseline model was ResNet-18 pretrained on ImageNet. I replaced the final fully connected layer with a new linear classifier with one output per flower class. In the model creation, push the last fc with size = 512 for Restnet-18, and other is 256. Images were preprocessed using the normalization and resizing associated with the pretrained weights. The model was trained with mini-batches, AdamW, cross-entropy loss, validation after each epoch, and the best checkpoint selected by validation macro F1. Note that the scheduler has been applied to auto adjust learning rate.

Experiments:
1. ResNet-18 without augmentation. This was the baseline and tests whether pretrained ImageNet features transfer directly to flowers.
2. ResNet-18 with random augmentation. I added random resized crop, horizontal flip, rotation, and color jitter to improve robustness and reduce overfitting.
3. MobileNetV3-Small with augmentation. This tests a different pretrained architecture with fewer parameters. 

This repo is receated using macbook, therefore, device was set by a hardcode "mps", please change if you use a different os system.

Evidence for improvement was based on validation curves and final test macro F1, accuracy, and the classification report. The submitted run saves `history.csv`, `loss_curves.png`, `acc_curves.png`, `best_model.pt`for each experiment. Some one can find them in the run folders. The below is the example for based line not augmented:

![Training and validation loss curves](runs/resnet_noaug/loss_curves.png)
*Figure 1. Training and validation loss curves for ResNet18 without augmentation.*

![Training and validation accuracy curves](runs/resnet_noaug/acc_curves.png)
*Figure 2. Training and validation accuarcy curves for ResNet18 without augmentation.*

### Transfer Learning Results

| Experiment | Model | Augmentation | Macro F1 | Accuracy |
|------------|--------|--------------|---------:|---------:|
| Exp 1 | ResNet18 | No | 0.9278 | 0.9282 |
| Exp 2 | ResNet18 | Yes | **0.9351** | **0.9363** |
| Exp 3 | MobileNetV3-Small | Yes | 0.9016 | 0.9039 |

Table 1. Comparison of transfer learning experiments on the flower classification dataset.

## Part 2: LSGAN
I implemented an unconditional convolutional LSGAN from scratch in PyTorch. The FashionMNIST input images are padded from 28x28 to 32x32 and kept as one grayscale channel with values in [0,1]. The generator maps a 100-dimensional latent vector through transposed convolutions, batch normalization, and ReLU activations to produce a 32x32 grayscale image with sigmoid output. The discriminator uses strided convolutions, batch normalization, and LeakyReLU activations to map an image to a real/fake score.

The least-squares objective uses target 1 for real images and target 0 for generated images. Adam with learning rate 2e-4 and betas (0.5, 0.999) was used for both networks. Checkpoints and image samples are saved every epoch, making it possible to inspect training progress and choose the best checkpoint. The final submission includes generator/discriminator loss curves, checkpoint weights, intermediate samples, and a final 32-image grid.

For FID, use the provided course script on one selected checkpoint, generating the same number of fake images as one full epoch of real FashionMNIST images. The chosen checkpoint should be the one with visually best samples and lowest acceptable FID. Additional dataset: after verifying the FashionMNIST pipeline, the same LSGAN code can be reused with another image dataset by replacing the dataset loader and adapting the channel count/output activation if needed.
<div align="center">

<img src="runs/lsgan/samples/epoch_001.png" alt="Generated image after 1 epoch" width="500">

*Figure 3. Generated images after training for 1 epoch.*

</div>

<div align="center">

<img src="runs/lsgan/samples/epoch_020.png" alt="Generated image after 20 epochs" width="500">

*Figure 4. Generated images after training for 20 epochs.*
</div>

## Conclustion
After this lab, I learned how to use transfer learning with pretrained Torchvision models for image classification. I adapted pretrained models to the flower recognition task by replacing the classifier head and fine-tuning the network on the train, validation, and test splits.

I also implemented an unconditional convolutional LSGAN in PyTorch for FashionMNIST image generation. The model used a generator to create synthetic clothing images and a discriminator to distinguish real images from generated ones. During training, I saved checkpoints, plotted losses, and inspected generated samples to evaluate progress.

Overall, the lab helped me understand how pretrained models can be reused for classification tasks and how GAN-style models can be trained to generate images.