import numpy as np

features = np.load("features/8sec.npy")
print(features.shape)
print(features[:45])  # print first two feature vectors
