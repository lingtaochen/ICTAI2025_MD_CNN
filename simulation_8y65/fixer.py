from openmm.app import *
from openmm import *
from openmm.unit import *
from sys import stdout
import os
import pdbfixer

# Set the CUDA platform to enable GPU acceleration
platform = Platform.getPlatformByName('CUDA')

# Specify the device index to use all available GPUs
properties = {'DeviceIndex': '0,1,2,3,4,5,6,7'}  # Assuming 8 GPUs are indexed from 0 to 7

# Load the CIF file and fix it using PDBFixer
fixer = pdbfixer.PDBFixer(filename='8y65.pdb')
fixer.findMissingResidues()
fixer.findMissingAtoms()
fixer.addMissingAtoms()
fixer.addMissingHydrogens()

# Calculate the bounding box of the system (to determine the box size)
positions = fixer.positions
min_pos = [min([pos[i].value_in_unit(nanometers) for pos in positions]) for i in range(3)]
max_pos = [max([pos[i].value_in_unit(nanometers) for pos in positions]) for i in range(3)]

# Compute the box size with a 10 Å buffer
buffer = 1.0  # 1.0 nm = 10 Å
box_size = [(max_pos[i] - min_pos[i] + buffer * 2) for i in range(3)]

# Set the periodic box vectors
fixer.topology.setPeriodicBoxVectors([
    [box_size[0], 0, 0],
    [0, box_size[1], 0],
    [0, 0, box_size[2]]
])

# Write the fixed structure to a new PDB file with the box dimensions
with open('8y65_fixed_with_box.pdb', 'w') as f:
    PDBFile.writeFile(fixer.topology, fixer.positions, f)
