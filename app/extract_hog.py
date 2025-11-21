import cv2
import numpy as np
from skimage.feature import hog
from sklearn.base import BaseEstimator, TransformerMixin

class HOGTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        feats = []
        for img in X:
            # img seharusnya adalah array BGR (H, W, 3)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            feat = hog(
                gray,
                orientations=8,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm="L2-Hys",
                visualize=False,
                feature_vector=True
            )
            feats.append(feat)

        return np.array(feats)
