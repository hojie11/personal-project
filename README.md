# Modified StarGAN-v2 for 3D-Aware Image Synthesis

This project is a modification of the original StarGAN-v2 that incorporates a 3D representation based on the EG3D paper. The goal is to create a geometry-aware GAN capable of performing style transfer using a `tri-plane` data representation.

This repository was created for research purposes by an individual developer. The following sections detail the project's architecture, usage, and preliminary results.

## Overview

This project was born from an interest in combining the strengths of two influential models: **StarGAN-v2** and **EG3D**. The primary motivations were:

1.  To explore the application of EG3D's `tri-plane` data representation within a different GAN architecture.
2.  To develop a model that performs style transfer by directly taking a source image and a style reference image as input. This is in contrast to other methods like pSp or e4e, which often require an intermediate step of encoding an image into a latent vector.

## Architecture

The model's framework was modified to integrate the `tri-plane` representation for 3D-aware synthesis. The diagram below illustrates the high-level architecture:

<p align="center"><img src="./assets/framework.jpg" width="70%", height="70%"></p>

The key components of the pipeline are:
- **Inputs**: The model takes a **source image** and a **style reference image**.
- **Generator**: A style vector is extracted from the reference image and applied to the source image. The generator then produces a `tri-plane representation` of the result.
- **Volume Rendering**: The `tri-plane` representation is volume-rendered to create the final output image.
- **Discriminator**: The discriminator follows the original StarGAN-v2 pipeline but is also **pose-aware**, as it takes camera parameters as an additional input during training.

## Preliminary Results

The model was trained for **3.7 million iterations** on a single NVIDIA RTX A6000 GPU (48GB VRAM). The images below show a sample of the results. The camera pose for the generated image was set arbitrarily and was not taken from the reference image.

#### Generated Image vs. Reference
<p align="center">
<img src="./assets/reference.jpg" width="70%", height="70%">
</p>

#### Generated Depth Map
<p align="center">
<img src="./assets/depth.jpg" width="70%", height="70%">
</p>

### Analysis of Results
- The model has not yet fully converged, and style transfer is not performing as expected. This is likely due to the challenges of training from scratch without a pre-trained model.
- The depth map shows a significant number of artifacts.
- On a positive note, the model is successfully responding to changes in camera parameters, indicating that it has learned some geometric properties.
- Certain features, like the glasses in the depth map, are rendered with reasonable clarity, suggesting that performance could improve with further training.

## Setup and Installation

This project requires Python 3.6+ and several scientific computing libraries. The original StarGAN-v2 project recommends using Conda for environment management.

### Dependencies

The key Python dependencies are:
- PyTorch
- TorchVision
- OpenCV
- scikit-image
- Pillow
- Munch
- tqdm

Here is the full list of recommended packages and versions from the original StarGAN-v2 repository:

```
python=3.6.7
pytorch=1.4.0
torchvision=0.5.0
opencv-python==4.1.2.30
ffmpeg-python==0.2.0
scikit-image==0.16.2
pillow==7.0.0
scipy==1.2.1
tqdm==4.43.0
munch==2.5.0
```

You can set up the environment using Conda and Pip:

```bash
# It is recommended to use a Conda environment
conda create -n stargan-v2-3d python=3.7
conda activate stargan-v2-3d

# Install PyTorch and TorchVision (adjust for your CUDA version if necessary)
conda install -y pytorch=1.4.0 torchvision=0.5.0 cudatoolkit=10.0 -c pytorch

# Install other dependencies
pip install opencv-python==4.1.2.30 ffmpeg-python==0.2.0 scikit-image==0.16.2
pip install pillow==7.0.0 scipy==1.2.1 tqdm==4.43.0 munch==2.5.0
```

## Usage

The `main.py` script in the `stargan-v2` directory is the main entry point for training, sampling, and evaluation.

### Training

To train the model, you can run a command similar to the following. This example is for distributed training.

```bash
python stargan-v2/main.py \
    --is_distributed=True \
    --mode=train \
    --batch_size=8 \
    --val_batch_size=16 \
    --gen_pose_cond=True \
    --resume_iter=930000 \
    --lambda_ds=0.52
```

### Sampling (Generating Images)

To generate images using a trained model, use the `sample` mode:

```bash
python stargan-v2/main.py \
    --mode=sample \
    --val_batch_size=8 \
    --resume_iter=920000
```

*Note: The `resume_iter` argument should be set to the iteration number of the checkpoint you wish to use.*

## License

The code in the `stargan-v2` directory is based on the official StarGAN-v2 repository and is licensed under the **Creative Commons Attribution-NonCommercial 4.0 International License**. See the `stargan-v2/LICENSE` file for more details.

## References and Acknowledgements

This project builds upon the work of the following papers and repositories:

- **StarGAN v2:** *Diverse Image Synthesis for Multiple Domains*
  - [Paper](https://arxiv.org/abs/1912.01865)
  - [GitHub](https://github.com/clovaai/stargan-v2)
- **EG3D:** *Efficient Geometry-aware 3D Generative Adversarial Networks*
  - [Paper](https://arxiv.org/abs/2112.07945)
  - [GitHub](https://github.com/NVlabs/eg3d)

This repository was created for research and learning purposes.
