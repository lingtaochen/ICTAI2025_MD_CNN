import os
import MDAnalysis as mda
from MDAnalysis.coordinates.DCD import DCDWriter

# Path to the folder containing DCD files
folder_path = "output_dcd_files/8y65_200ns/"

# Path to your reference PDB file
pdb_file = "filtered_8y65_fixed_with_box.pdb"

# Output combined DCD file name
output_dcd = "combined_trajectory_og.dcd"

# Get all DCD files in the folder, sorted by step number
def extract_step(filename):
    return int(filename.split('_')[1].replace('.dcd', ''))

dcd_files = sorted([f for f in os.listdir(folder_path) if f.endswith('.dcd')], key=extract_step)

if not dcd_files:
    raise FileNotFoundError("No DCD files found in the specified folder.")

# Load the reference PDB file
universe = mda.Universe(pdb_file)

# Create a DCD writer for the combined trajectory
with DCDWriter(os.path.join(folder_path, output_dcd), universe.atoms.n_atoms) as w:
    
    for dcd_file in dcd_files:
        try:
            # Load each DCD file
            traj = mda.Universe(pdb_file, os.path.join(folder_path, dcd_file))
            
            # Write all frames from this DCD to the combined DCD
            for ts in traj.trajectory:
                w.write(traj.atoms)
            
            print(f"Successfully processed: {dcd_file}")
        except OSError as e:
            print(f"Error processing {dcd_file}: {str(e)}")
            continue  # Skip to the next file

print(f"Combined DCD file created: {os.path.join(folder_path, output_dcd)}")

# Verify the combined DCD
try:
    combined_universe = mda.Universe(pdb_file, os.path.join(folder_path, output_dcd))
    print(f"Total frames in combined trajectory: {len(combined_universe.trajectory)}")
except Exception as e:
    print(f"Error verifying combined DCD: {str(e)}")