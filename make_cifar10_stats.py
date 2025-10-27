import torch, torchvision as tv, numpy as np
from fid import compute_stats
from data import get_cifar10

def main():
    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    # load test set as [0,1] tensors (undo normalization)
    ds = tv.datasets.CIFAR10(root='./data', train=False, download=True, transform=tv.transforms.ToTensor())
    dl = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=False, num_workers=2)
    xs = []
    for x,_ in dl:
        xs.append(x)   # already [0,1]
    X = torch.cat(xs, dim=0)  # [10000,3,32,32]
    mu, sigma = compute_stats(X, device)
    np.save('cifar10_test_mu.npy', mu); np.save('cifar10_test_sigma.npy', sigma)
    print('Saved cifar10_test_mu.npy and cifar10_test_sigma.npy')

if __name__=='__main__':
    main()
