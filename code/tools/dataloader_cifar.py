import pickle 
import os
import numpy as np
import torch

class DataLoaderCIFAR10:

    def __init__(self, path):
        self.path = path
        self.num_batches = 5
        self.data_cache = []
        self._load_all_batches()

    def _load_all_batches(self):
        """Preloads all data batches into memory"""

        for batch_index in range(self.num_batches):
            file = f"data_batch_{batch_index + 1}"
            file_path = os.path.join(self.path, file)

            with open(file_path, 'rb') as data:
                batch = pickle.load(data, encoding='bytes')
                data = batch[b'data'].reshape(-1, 3, 32, 32)
                labels = np.array(batch[b'labels'])
                self.data_cache.append((data, labels))

    def load_batch(self, batch_index: int, max_images: int = 1000) -> dict:
        """Fetches data from preloaded batches, randomizes, and limits to max_images."""
        data, labels = self.data_cache[batch_index]

        indices = np.random.permutation(len(data))
        data = data[indices]
        labels = labels[indices]

        data = data[:max_images]
        labels = labels[:max_images]

        images = torch.tensor(data, dtype=torch.float32) / 255.0
        targets = torch.tensor(labels, dtype=torch.long)

        return {"images": images, "labels": targets}
    
    def load_test_batch(self, max_images: int = 10000) -> dict:
        """Unpacks test batch into dict with a maximum number of images and randomizes the order"""
        
        file_path = os.path.join(self.path, 'test_batch')
        with open(file_path, 'rb') as data:
            batch = pickle.load(data, encoding='bytes')

        data = batch[b'data'][:max_images]
        labels = batch[b'labels'][:max_images]

        data = data.reshape(-1, 3, 32, 32)

        indices = np.random.permutation(len(data))
        data = data[indices]
        labels = np.array(labels)[indices]

        images = torch.tensor(data, dtype=torch.float32) / 255.0
        targets = torch.tensor(labels, dtype=torch.long)

        return {"images": images, "labels": targets}
    
    def load_all_to_gpu(self, device='cuda'):
        """Pre-load ALL training data to GPU memory as single tensors.
        Returns (all_images, all_labels) tuple on GPU for zero-overhead training with GPU-side shuffling."""
        all_images_list = []
        all_labels_list = []
        
        for batch_index in range(self.num_batches):
            data, labels = self.data_cache[batch_index]
            all_images_list.append(data)
            all_labels_list.append(labels)
        
        # Concatenate all batches
        all_images = np.concatenate(all_images_list, axis=0)
        all_labels = np.concatenate(all_labels_list, axis=0)
        
        # Convert to tensors and move to GPU
        images_tensor = torch.tensor(all_images, dtype=torch.float32, device=device) / 255.0
        labels_tensor = torch.tensor(all_labels, dtype=torch.long, device=device)
        
        return images_tensor, labels_tensor