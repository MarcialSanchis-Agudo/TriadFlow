import torch, torchvision as tv

def get_cifar10(root, batch_size, num_workers=2, train=True, subset=None, img_size=32, aug=True):
    tx = []
    if img_size != 32:
        tx.append(tv.transforms.Resize((img_size, img_size)))
    if train and aug:
        tx.append(tv.transforms.RandomHorizontalFlip())
    tx += [
        tv.transforms.ToTensor(),
        tv.transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5)),
    ]
    trans = tv.transforms.Compose(tx)
    ds_full = tv.datasets.CIFAR10(root=root, train=train, download=True, transform=trans)

    if subset is not None and subset > 0 and subset < len(ds_full):
        # deterministic small subset for quick tests
        idx = list(range(subset))
        ds = torch.utils.data.Subset(ds_full, idx)
    else:
        ds = ds_full

    dl = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=train, num_workers=num_workers, drop_last=train
    )
    return dl
