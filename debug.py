# from dataset.dataset import GraphWClipDataset
import os
from dataset.dataset import GraphWClipDataset

if __name__ == "__main__":
    data = GraphWClipDataset()
    G = data[4]