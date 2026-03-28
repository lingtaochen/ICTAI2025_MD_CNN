import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import pickle
import warnings
from scipy.spatial.distance import pdist, squareform
from scipy.ndimage import gaussian_filter

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

warnings.filterwarnings('ignore')

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# Configure GPU settings
def setup_gpus():
    """Setup GPUs for distributed training"""
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            # Enable memory growth for all GPUs
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            
            print(f"Found {len(gpus)} GPU(s):")
            for i, gpu in enumerate(gpus):
                print(f"  GPU {i}: {gpu.name}")
                
            # Create distributed strategy
            if len(gpus) > 1:
                strategy = tf.distribute.MirroredStrategy()
                print(f"Using MirroredStrategy with {strategy.num_replicas_in_sync} replicas")
            else:
                strategy = tf.distribute.get_strategy()
                print("Using single GPU strategy")
                
        except RuntimeError as e:
            print(f"GPU setup error: {e}")
            strategy = tf.distribute.get_strategy()
    else:
        print("No GPUs found, using CPU")
        strategy = tf.distribute.get_strategy()
    
    return strategy

def get_gpu_memory_info():
    """Get GPU memory information"""
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        for i, gpu in enumerate(gpus):
            try:
                # Get memory info
                memory_info = tf.config.experimental.get_memory_info(gpu.name)
                current_mb = memory_info['current'] / (1024**2)
                peak_mb = memory_info['peak'] / (1024**2)
                print(f"GPU {i} Memory - Current: {current_mb:.1f} MB, Peak: {peak_mb:.1f} MB")
            except Exception as e:
                print(f"Could not get memory info for GPU {i}: {e}")

# Setup GPUs at module level
STRATEGY = setup_gpus()

class ProteinStructureProcessor:
    """Process PDB files and extract Cα atomic features for 3D CNN model"""
    
    def __init__(self, pdb_folder, csv_file, cache_folder="processed_structures_3dcnn"):
        self.pdb_folder = pdb_folder
        self.csv_file = csv_file
        self.cache_folder = cache_folder
        self.amino_acids = {
            'ALA': 0, 'ARG': 1, 'ASN': 2, 'ASP': 3, 'CYS': 4, 'GLN': 5,
            'GLU': 6, 'GLY': 7, 'HIS': 8, 'ILE': 9, 'LEU': 10, 'LYS': 11,
            'MET': 12, 'PHE': 13, 'PRO': 14, 'SER': 15, 'THR': 16, 'TRP': 17,
            'TYR': 18, 'VAL': 19
        }
        
        # Create cache folder if it doesn't exist
        if not os.path.exists(self.cache_folder):
            os.makedirs(self.cache_folder)
            print(f"Created cache folder: {self.cache_folder}")
    
    def get_cache_path(self, pdb_id):
        """Get cache file path for a PDB ID"""
        return os.path.join(self.cache_folder, f"{pdb_id}.pkl")
    
    def save_processed_structure(self, pdb_id, voxel_grid, contact_map, distance_map, num_residues):
        """Save processed structure to cache"""
        cache_path = self.get_cache_path(pdb_id)
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump({
                    'voxel_grid': voxel_grid,
                    'contact_map': contact_map,
                    'distance_map': distance_map,
                    'num_residues': num_residues,
                    'pdb_id': pdb_id
                }, f)
        except Exception as e:
            print(f"Error saving cache for {pdb_id}: {e}")
    
    def load_processed_structure(self, pdb_id):
        """Load processed structure from cache"""
        cache_path = self.get_cache_path(pdb_id)
        
        if not os.path.exists(cache_path):
            return None
            
        try:
            with open(cache_path, 'rb') as f:
                data = pickle.load(f)
                return data['voxel_grid'], data['contact_map'], data['distance_map'], data['num_residues']
        except Exception as e:
            print(f"Error loading cache for {pdb_id}: {e}")
            # Remove corrupted cache file
            if os.path.exists(cache_path):
                os.remove(cache_path)
            return None
    
    def get_hydrophobicity(self, residue):
        """Get hydrophobicity score for residue (Kyte-Doolittle scale)"""
        hydrophobicity_scale = {
            'ALA': 0.31, 'ARG': -1.01, 'ASN': -0.60, 'ASP': -0.77, 'CYS': 1.54,
            'GLN': -0.22, 'GLU': -0.64, 'GLY': 0.00, 'HIS': 0.13, 'ILE': 1.80,
            'LEU': 1.70, 'LYS': -0.99, 'MET': 1.23, 'PHE': 1.79, 'PRO': 0.72,
            'SER': -0.04, 'THR': 0.26, 'TRP': 2.25, 'TYR': 0.96, 'VAL': 1.22
        }
        return hydrophobicity_scale.get(residue, 0.0)
    
    def get_charge(self, residue):
        """Get charge for residue at physiological pH"""
        charge_scale = {
            'ALA': 0, 'ARG': 1, 'ASN': 0, 'ASP': -1, 'CYS': 0,
            'GLN': 0, 'GLU': -1, 'GLY': 0, 'HIS': 0, 'ILE': 0,
            'LEU': 0, 'LYS': 1, 'MET': 0, 'PHE': 0, 'PRO': 0,
            'SER': 0, 'THR': 0, 'TRP': 0, 'TYR': 0, 'VAL': 0
        }
        return charge_scale.get(residue, 0)
    
    def get_volume(self, residue):
        """Get van der Waals volume for residue"""
        volume_scale = {
            'ALA': 88.6, 'ARG': 173.4, 'ASN': 114.1, 'ASP': 111.1, 'CYS': 108.5,
            'GLN': 143.8, 'GLU': 138.4, 'GLY': 60.1, 'HIS': 153.2, 'ILE': 166.7,
            'LEU': 166.7, 'LYS': 168.6, 'MET': 162.9, 'PHE': 189.9, 'PRO': 112.7,
            'SER': 89.0, 'THR': 116.1, 'TRP': 227.8, 'TYR': 193.6, 'VAL': 140.0
        }
        return volume_scale.get(residue, 0.0) / 100.0  # Normalize to 0-2 range
        
    def parse_pdb_file(self, pdb_file):
        """Parse PDB file and extract only Cα atoms"""
        atoms = []
        
        try:
            with open(pdb_file, 'r') as f:
                for line in f:
                    if line.startswith('ATOM'):
                        # Extract atom information
                        atom_name = line[12:16].strip()
                        residue_name = line[17:20].strip()
                        residue_number = line[22:26].strip()
                        chain_id = line[21:22].strip()
                        x = float(line[30:38])
                        y = float(line[38:46])
                        z = float(line[46:54])
                        
                        # Only process Cα atoms
                        if atom_name == 'CA' and residue_name in self.amino_acids:
                            atoms.append({
                                'coords': [x, y, z],
                                'element': 'C',  # Cα is always carbon
                                'residue': residue_name,
                                'atom_name': atom_name,
                                'residue_number': residue_number,
                                'chain_id': chain_id
                            })
        except Exception as e:
            print(f"Error parsing {pdb_file}: {e}")
            return []
            
        return atoms
    
    def create_voxel_grid(self, atoms, grid_size=32, voxel_size=1.0):
        """Create 3D voxel grid representation of protein structure"""
        if len(atoms) == 0:
            return np.zeros((grid_size, grid_size, grid_size, 4))
        
        # Get coordinates
        coords = np.array([atom['coords'] for atom in atoms])
        
        # Center the coordinates
        center = np.mean(coords, axis=0)
        coords_centered = coords - center
        
        # Calculate grid bounds
        half_size = (grid_size * voxel_size) / 2
        
        # Initialize voxel grid with 4 channels: density, hydrophobicity, charge, volume
        voxel_grid = np.zeros((grid_size, grid_size, grid_size, 4))
        
        for i, atom in enumerate(atoms):
            coord = coords_centered[i]
            
            # Convert to voxel indices
            voxel_x = int((coord[0] + half_size) / voxel_size)
            voxel_y = int((coord[1] + half_size) / voxel_size)
            voxel_z = int((coord[2] + half_size) / voxel_size)
            
            # Check bounds
            if (0 <= voxel_x < grid_size and 
                0 <= voxel_y < grid_size and 
                0 <= voxel_z < grid_size):
                
                # Fill voxel with properties
                voxel_grid[voxel_x, voxel_y, voxel_z, 0] = 1.0  # Density
                voxel_grid[voxel_x, voxel_y, voxel_z, 1] = self.get_hydrophobicity(atom['residue'])
                voxel_grid[voxel_x, voxel_y, voxel_z, 2] = self.get_charge(atom['residue'])
                voxel_grid[voxel_x, voxel_y, voxel_z, 3] = self.get_volume(atom['residue'])
        
        # Apply Gaussian smoothing to make the representation more continuous
        for channel in range(4):
            voxel_grid[:, :, :, channel] = gaussian_filter(voxel_grid[:, :, :, channel], sigma=0.5)
        
        return voxel_grid
    
    def create_contact_map(self, atoms, contact_threshold=8.0, map_size=64):
        """Create 2D contact map from Cα atoms"""
        if len(atoms) == 0:
            return np.zeros((map_size, map_size))
        
        # Get coordinates
        coords = np.array([atom['coords'] for atom in atoms])
        n_atoms = len(coords)
        
        # Calculate pairwise distances
        distances = squareform(pdist(coords))
        
        # Create contact map
        contact_map = (distances < contact_threshold).astype(float)
        
        # Resize to fixed size
        if n_atoms != map_size:
            # Simple interpolation for resizing
            from scipy.ndimage import zoom
            zoom_factor = map_size / n_atoms
            contact_map = zoom(contact_map, zoom_factor, order=1)
            contact_map = (contact_map > 0.5).astype(float)
        
        return contact_map
    
    def create_distance_map(self, atoms, max_distance=20.0, map_size=64):
        """Create 2D distance map from Cα atoms"""
        if len(atoms) == 0:
            return np.zeros((map_size, map_size))
        
        # Get coordinates
        coords = np.array([atom['coords'] for atom in atoms])
        n_atoms = len(coords)
        
        # Calculate pairwise distances
        distances = squareform(pdist(coords))
        
        # Normalize distances
        distance_map = np.clip(distances / max_distance, 0, 1)
        
        # Resize to fixed size
        if n_atoms != map_size:
            from scipy.ndimage import zoom
            zoom_factor = map_size / n_atoms
            distance_map = zoom(distance_map, zoom_factor, order=1)
        
        return distance_map
    
    def process_protein_with_smart_truncation(self, pdb_id, truncation_method='center_of_mass', 
                                            max_residues=1000, grid_size=32, map_size=64):
        """Process protein structure and create 3D voxel grid and 2D maps"""
        # First, try to load from cache
        cached_data = self.load_processed_structure(pdb_id)
        if cached_data is not None:
            return cached_data

        '''
        # If not in cache, process the PDB file
        pdb_file = os.path.join(self.pdb_folder, f"{pdb_id}.ent.pdb")
        '''

        # If not in cache, dynamically find the correct PDB file by checking for both
        # the new format (.pdb) and the old format (.ent.pdb).
    
        pdb_file_primary = os.path.join(self.pdb_folder, f"{pdb_id}.pdb")
        pdb_file_secondary = os.path.join(self.pdb_folder, f"{pdb_id}.ent.pdb")
    
        if os.path.exists(pdb_file_primary):
            pdb_file = pdb_file_primary
        elif os.path.exists(pdb_file_secondary):
            pdb_file = pdb_file_secondary
        else:
            # If neither file format is found, print an error and skip processing.
            print(f"Error: Could not find PDB file for ID '{pdb_id}' as either '{pdb_id}.pdb' or '{pdb_id}.ent.pdb'")
            return None
        
        if not os.path.exists(pdb_file):
            print(f"PDB file not found: {pdb_file}")
            return None, None, None, None
        
        atoms = self.parse_pdb_file(pdb_file)
        
        if len(atoms) == 0:
            print(f"No valid Cα atoms found in {pdb_file}")
            return None, None, None, None
        
        # Apply smart truncation if needed
        if len(atoms) > max_residues:
            print(f"Applying {truncation_method} truncation to {pdb_id} ({len(atoms)} -> {max_residues} residues)")
            
            truncator = ProteinTruncationMethods(max_residues)
            
            # Use center of mass truncation for simplicity
            coords = np.array([atom['coords'] for atom in atoms])
            center_of_mass = np.mean(coords, axis=0)
            distances_from_com = np.linalg.norm(coords - center_of_mass, axis=1)
            selected_indices = np.argsort(distances_from_com)[:max_residues]
            
            atoms = [atoms[i] for i in selected_indices]
        
        # Create representations
        voxel_grid = self.create_voxel_grid(atoms, grid_size=grid_size)
        contact_map = self.create_contact_map(atoms, map_size=map_size)
        distance_map = self.create_distance_map(atoms, map_size=map_size)
        
        num_residues = len(atoms)
        
        # Save to cache
        self.save_processed_structure(pdb_id, voxel_grid, contact_map, distance_map, num_residues)
        print(f"Processed and cached: {pdb_id} ({num_residues} residues)")
        
        return voxel_grid, contact_map, distance_map, num_residues

def prepare_dataset_for_3dcnn(processor, csv_file, max_residues=1000, truncation_method='center_of_mass',
                              grid_size=32, map_size=64):
    """Prepare dataset for 3D CNN training"""
    # Load pKd data
    df = pd.read_csv(csv_file)
    
    voxel_grids = []
    contact_maps = []
    distance_maps = []
    pkd_values = []
    valid_ids = []
    
    print(f"Processing {len(df)} proteins for 3D CNN...")
    processed_count = 0
    
    for idx, row in df.iterrows():
        pdb_id = row['PDB_ID']
        pkd = row['pKd']
        
        # Process protein structure
        voxel_grid, contact_map, distance_map, num_residues = processor.process_protein_with_smart_truncation(
            pdb_id, truncation_method=truncation_method, max_residues=max_residues,
            grid_size=grid_size, map_size=map_size
        )
        
        if voxel_grid is not None and num_residues > 0:
            voxel_grids.append(voxel_grid)
            contact_maps.append(contact_map)
            distance_maps.append(distance_map)
            pkd_values.append(pkd)
            valid_ids.append(pdb_id)
            processed_count += 1
            '''
            # Count CA atoms involved in each representation
            ca_in_voxel = np.sum(voxel_grid[:, :, :, 0] > 0)
            ca_in_contact = np.trace(contact_map) if contact_map.shape[0] == contact_map.shape[1] else 0
            ca_in_distance = np.count_nonzero(np.sum(distance_map, axis=0))  # Count residues contributing to at least one distance

            print(f"{pdb_id} - Cα atoms (original): {num_residues}, "
                  f"in voxel grid: ~{ca_in_voxel}, "
                  f"in contact map: ~{int(min(contact_map.shape[0], contact_map.shape[1]))}, "
                  f"in distance map: ~{ca_in_distance}")
            '''

    
    print(f"Successfully processed {processed_count} proteins")
    
    return (np.array(voxel_grids), np.array(contact_maps), np.array(distance_maps), 
            np.array(pkd_values), valid_ids)

class ProteinTruncationMethods:
    """Advanced methods for intelligently truncating protein structures"""
    
    def __init__(self, max_residues=1000):
        self.max_residues = max_residues
    
    def truncate_by_center_of_mass(self, atoms, node_features, edges, max_residues=None):
        """Truncate by selecting residues closest to center of mass"""
        if max_residues is None:
            max_residues = self.max_residues
            
        num_residues = len(atoms)
        if num_residues <= max_residues:
            return atoms, node_features, edges, list(range(num_residues))
        
        # Calculate center of mass
        coords = np.array([atom['coords'] for atom in atoms])
        center_of_mass = np.mean(coords, axis=0)
        
        # Calculate distances from center of mass
        distances_from_com = np.linalg.norm(coords - center_of_mass, axis=1)
        
        # Select the closest residues to center of mass
        selected_indices = np.argsort(distances_from_com)[:max_residues]
        selected_indices = np.sort(selected_indices)
        
        # Truncate atoms
        truncated_atoms = [atoms[i] for i in selected_indices]
        
        return truncated_atoms, None, None, selected_indices

class Protein3DCNNModel:
    """Lightweight 3D CNN model for protein pKd prediction"""
    
    def __init__(self, grid_size=32, map_size=64, strategy=None):
        self.grid_size = grid_size
        self.map_size = map_size
        self.strategy = strategy or tf.distribute.get_strategy()
        with self.strategy.scope():
            self.model = self.build_model()
    
    def build_model(self):
        """Build the 3D CNN model"""
        # Input layers
        voxel_input = layers.Input(shape=(self.grid_size, self.grid_size, self.grid_size, 4), name='voxel_grid')
        contact_input = layers.Input(shape=(self.map_size, self.map_size, 1), name='contact_map')
        distance_input = layers.Input(shape=(self.map_size, self.map_size, 1), name='distance_map')
        
        # 3D CNN branch for voxel grid
        x3d = layers.Conv3D(32, (3, 3, 3), activation='relu', padding='same')(voxel_input)
        x3d = layers.BatchNormalization()(x3d)
        x3d = layers.MaxPooling3D((2, 2, 2))(x3d)
        
        x3d = layers.Conv3D(64, (3, 3, 3), activation='relu', padding='same')(x3d)
        x3d = layers.BatchNormalization()(x3d)
        x3d = layers.MaxPooling3D((2, 2, 2))(x3d)
        
        x3d = layers.Conv3D(128, (3, 3, 3), activation='relu', padding='same')(x3d)
        x3d = layers.BatchNormalization()(x3d)
        x3d = layers.MaxPooling3D((2, 2, 2))(x3d)
        
        # Global average pooling for 3D features
        x3d = layers.GlobalAveragePooling3D()(x3d)
        
        # 2D CNN branch for contact map
        x_contact = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(contact_input)
        x_contact = layers.BatchNormalization()(x_contact)
        x_contact = layers.MaxPooling2D((2, 2))(x_contact)
        
        x_contact = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x_contact)
        x_contact = layers.BatchNormalization()(x_contact)
        x_contact = layers.MaxPooling2D((2, 2))(x_contact)
        
        x_contact = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x_contact)
        x_contact = layers.BatchNormalization()(x_contact)
        x_contact = layers.GlobalAveragePooling2D()(x_contact)
        
        # 2D CNN branch for distance map
        x_distance = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(distance_input)
        x_distance = layers.BatchNormalization()(x_distance)
        x_distance = layers.MaxPooling2D((2, 2))(x_distance)
        
        x_distance = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x_distance)
        x_distance = layers.BatchNormalization()(x_distance)
        x_distance = layers.MaxPooling2D((2, 2))(x_distance)
        
        x_distance = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x_distance)
        x_distance = layers.BatchNormalization()(x_distance)
        x_distance = layers.GlobalAveragePooling2D()(x_distance)
        
        # Concatenate all features
        combined = layers.concatenate([x3d, x_contact, x_distance])
        
        # Dense layers for final prediction
        x = layers.Dense(256, activation='relu')(combined)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(0.1)(x)
        
        # Output layer
        output = layers.Dense(1, activation='linear', name='pkd_prediction')(x)
        
        return tf.keras.Model(inputs=[voxel_input, contact_input, distance_input], outputs=output)
    
    def compile_model(self, learning_rate=0.001):
        """Compile the model"""
        with self.strategy.scope():
            optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
            self.model.compile(
                optimizer=optimizer,
                loss='mse',
                metrics=['mae']
            )
    
    def train(self, train_data, val_data, epochs=100, batch_size=32):
        """Train the model"""
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        ]
        
        print(f"Training with batch size: {batch_size}")
        
        history = self.model.fit(
            train_data,
            validation_data=val_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history

def create_3dcnn_dataset(voxel_grids, contact_maps, distance_maps, pkd_values, batch_size=32):
    """Create TensorFlow dataset for 3D CNN"""
    # Add channel dimension to 2D maps
    contact_maps_expanded = np.expand_dims(contact_maps, axis=-1)
    distance_maps_expanded = np.expand_dims(distance_maps, axis=-1)
    
    dataset = tf.data.Dataset.from_tensor_slices((
        {
            'voxel_grid': voxel_grids.astype(np.float32),
            'contact_map': contact_maps_expanded.astype(np.float32),
            'distance_map': distance_maps_expanded.astype(np.float32)
        },
        pkd_values.astype(np.float32)
    ))
    
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset

def manage_cache(processor, action="info"):
    """Manage processed structure cache"""
    if action == "info":
        cache_files = [f for f in os.listdir(processor.cache_folder) if f.endswith('.pkl')]
        print(f"Cache folder: {processor.cache_folder}")
        print(f"Cached structures: {len(cache_files)}")
        return len(cache_files)
    
    elif action == "clear":
        cache_files = [f for f in os.listdir(processor.cache_folder) if f.endswith('.pkl')]
        for cache_file in cache_files:
            os.remove(os.path.join(processor.cache_folder, cache_file))
        print(f"Cleared {len(cache_files)} cached structures")
    
    elif action == "size":
        total_size = 0
        for f in os.listdir(processor.cache_folder):
            if f.endswith('.pkl'):
                total_size += os.path.getsize(os.path.join(processor.cache_folder, f))
        print(f"Cache size: {total_size / (1024*1024):.2f} MB")
        return total_size

def main():
    """Main training pipeline"""
    # Configuration
    PDB_FOLDER = "all_PDB_2/pdb_folder"
    CSV_FILE = "data/kd_results.csv"
    MAX_RESIDUES = 1000
    GRID_SIZE = 32
    MAP_SIZE = 64
    BATCH_SIZE = 16


    #GRID_SIZE = 64
    #MAP_SIZE = 512
    
    # Initialize processor
    processor = ProteinStructureProcessor(PDB_FOLDER, CSV_FILE, cache_folder="processed_structures_3dcnn")
    
    # Show cache info
    print("Cache Status:")
    manage_cache(processor, "info")
    manage_cache(processor, "size")
    print()
    
    # Prepare dataset
    print("Processing protein structures for 3D CNN...")
    voxel_grids, contact_maps, distance_maps, pkd_values, valid_ids = prepare_dataset_for_3dcnn(
        processor, CSV_FILE, MAX_RESIDUES, grid_size=GRID_SIZE, map_size=MAP_SIZE
    )
    
    if len(voxel_grids) == 0:
        print("No valid protein structures found!")
        return
    
    # Show final cache status
    print("\nFinal Cache Status:")
    manage_cache(processor, "info")
    manage_cache(processor, "size")
    print()
    
    # Show dataset statistics
    print(f"Dataset Statistics:")
    print(f"  Total proteins: {len(voxel_grids)}")
    print(f"  Voxel grid shape: {voxel_grids[0].shape}")
    print(f"  Contact map shape: {contact_maps[0].shape}")
    print(f"  Distance map shape: {distance_maps[0].shape}")
    print()
    
    # Split data
    total_indices = list(range(len(voxel_grids)))
    
    # Split: 80% train, 10% val, 10% test
    train_val_indices, test_indices = train_test_split(
        total_indices, test_size=0.10, random_state=42
    )
    
    train_indices, val_indices = train_test_split(
        train_val_indices, test_size=1/9, random_state=42
    )
    
    # Create datasets
    train_voxel = voxel_grids[train_indices]
    train_contact = contact_maps[train_indices]
    train_distance = distance_maps[train_indices]
    train_pkd = pkd_values[train_indices]
    
    val_voxel = voxel_grids[val_indices]
    val_contact = contact_maps[val_indices]
    val_distance = distance_maps[val_indices]
    val_pkd = pkd_values[val_indices]
    
    test_voxel = voxel_grids[test_indices]
    test_contact = contact_maps[test_indices]
    test_distance = distance_maps[test_indices]
    test_pkd = pkd_values[test_indices]
    
    print(f"Training samples: {len(train_indices)}")
    print(f"Validation samples: {len(val_indices)}")
    print(f"Test samples: {len(test_indices)}\n")
    
    # Create TensorFlow datasets
    # The BATCH_SIZE needs to be adjusted for the number of replicas in the strategy
    global_batch_size = BATCH_SIZE * STRATEGY.num_replicas_in_sync
    
    train_dataset = create_3dcnn_dataset(
        train_voxel, train_contact, train_distance, train_pkd, batch_size=global_batch_size
    )
    val_dataset = create_3dcnn_dataset(
        val_voxel, val_contact, val_distance, val_pkd, batch_size=global_batch_size
    )
    test_dataset = create_3dcnn_dataset(
        test_voxel, test_contact, test_distance, test_pkd, batch_size=global_batch_size
    )
    
    print(f"Global batch size (per step): {global_batch_size}")
    print()

    # Build, compile, and train the model within the strategy scope
    with STRATEGY.scope():
        print("Building and compiling the model...")
        model_3dcnn = Protein3DCNNModel(grid_size=GRID_SIZE, map_size=MAP_SIZE, strategy=STRATEGY)
        model_3dcnn.compile_model(learning_rate=1e-4)
        model_3dcnn.model.summary()
    
    print("\nStarting model training...")
    history = model_3dcnn.train(
        train_dataset,
        val_dataset,
        epochs=1000,  # Increased epochs, EarlyStopping will handle overfitting
        batch_size=global_batch_size
    )
    
    # Plot training history
    print("\nPlotting training history...")
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['mae'], label='Training MAE')
    plt.plot(history.history['val_mae'], label='Validation MAE')
    plt.title('Mean Absolute Error Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Evaluate the model on the test set
    print("\nEvaluating model on the test set...")
    test_loss, test_mae = model_3dcnn.model.evaluate(test_dataset, verbose=1)
    print(f"Test Loss (MSE): {test_loss:.4f}")
    print(f"Test Mean Absolute Error: {test_mae:.4f}")

    # Make predictions on the test set
    print("Making predictions on the test set...")
    test_predictions = model_3dcnn.model.predict(test_dataset).flatten()
    
    # Calculate R-squared score
    r2 = r2_score(test_pkd, test_predictions)
    print(f"Test R-squared Score: {r2:.4f}")

    # Plot predicted vs actual values
    print("Plotting predicted vs. actual pKd values...")
    plt.figure(figsize=(8, 8))
    plt.scatter(test_pkd, test_predictions, alpha=0.6, edgecolors='k')
    plt.plot([min(test_pkd), max(test_pkd)], [min(test_pkd), max(test_pkd)], 'r--', lw=2, label='Ideal Fit')
    plt.xlabel("Actual pKd")
    plt.ylabel("Predicted pKd")
    plt.title(f"Predicted vs. Actual pKd Values (R² = {r2:.3f})")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Save the trained model
    print("\nSaving the trained model...")
    model_3dcnn.model.save("model/protein_3dcnn_pkd_model_o1.h5")
    print("Model saved as protein_3dcnn_pkd_model.h5")

if __name__ == '__main__':
    main()