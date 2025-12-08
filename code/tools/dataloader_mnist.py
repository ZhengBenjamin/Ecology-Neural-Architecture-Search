import numpy as np
import os
import struct
import torch

class DataLoaderMNIST:

    def __init__(self, path):
        self.path = path
        self.num_batches = 5
        self.data_cache = []
        self._load_all_batches()

    def _load_all_batches(self):
        """Preloads training data into memory, split into batches"""
        train_images_path = os.path.join(self.path, 'train-images.idx3-ubyte')
        train_labels_path = os.path.join(self.path, 'train-labels.idx1-ubyte')
        
        with open(train_images_path, 'rb') as f:
            magic, num_images = struct.unpack('>II', f.read(8))
            num_rows, num_cols = struct.unpack('>II', f.read(8))
            image_data = np.fromfile(f, dtype=np.uint8)
            images = image_data.reshape((num_images, 1, num_rows, num_cols))
        
        with open(train_labels_path, 'rb') as f:
            magic, num_labels = struct.unpack('>II', f.read(8))
            labels = np.fromfile(f, dtype=np.uint8)
        
        batch_size = len(images) // self.num_batches
        for i in range(self.num_batches):
            start_idx = i * batch_size
            end_idx = start_idx + batch_size if i < self.num_batches - 1 else len(images)
            batch_images = images[start_idx:end_idx]
            batch_labels = labels[start_idx:end_idx]
            self.data_cache.append((batch_images, batch_labels))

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
        test_images_path = os.path.join(self.path, 't10k-images.idx3-ubyte')
        test_labels_path = os.path.join(self.path, 't10k-labels.idx1-ubyte')
        
        with open(test_images_path, 'rb') as f:
            magic, num_images = struct.unpack('>II', f.read(8))
            num_rows, num_cols = struct.unpack('>II', f.read(8))
            image_data = np.fromfile(f, dtype=np.uint8)
            data = image_data.reshape((num_images, 1, num_rows, num_cols)) 
        
        with open(test_labels_path, 'rb') as f:
            magic, num_labels = struct.unpack('>II', f.read(8))
            labels = np.fromfile(f, dtype=np.uint8)
        
        data = data[:max_images]
        labels = labels[:max_images]

        # Randomize
        indices = np.random.permutation(len(data))
        data = data[indices]
        labels = labels[indices]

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



