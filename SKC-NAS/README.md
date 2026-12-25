# SKC-NAS:An automatic neural architecture search for skin lesion classification based on gradient and evolutionary optimization in latent space

Code for "SKC-NAS: An automatic neural architecture search for skin lesion classification based on gradient and evolutionary optimization in latent space"

## Dataset Preparation
The proposed method is evaluated on two skin lesion classification datasets:

Please download [HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) and [ISIC 2019](https://challenge.isic-archive.com/data/#2019).

## Architecture Search

To search the CNN architectures for HAM10000, please run:

```bash
python train_search.py
```

## To train architecture discovered by SKC-NAS:
To train the best architecture discovered by SKC-NAS, please run:
```bash
python train_final_arch.py
```


