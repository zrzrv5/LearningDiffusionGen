import dpdata
import os
import glob
from ase.io import read as ase_read

# decompress SmolSSE.zip to ./data/SmolSSE
# load all .data file:
#     1. check if number of types is exact 4
#     2. overwrite type name to Li, Si, P, S
#     3. save as .poscar file
# load all .poscar/.POSCAR file:
#     1. check if type is subset of Li, Si, P, S
#     3. save as .poscar file

RESOURCE_DIR = "./SmolSSE"
EXPORT_TO = "./structures/train"

data_list = [
    "CubeLMPMelted100K",
    "PassedFiles",
    "PassedFiles2",
    "PassedFiles3",
    "SSEQuench",
    "SSEQuench_Simple",
]
poscar_list = [
    "SSEMS"
]

# Init MultiSystem 
ms = dpdata.MultiSystems(type_map=["Li", "Si", "P", "S"])
for data_name in data_list:
    data_files = glob.glob(
        os.path.join(RESOURCE_DIR, data_name, "*.data")
    )
    for data_file in data_files:
        # use ase to read the data file
        atoms = ase_read(
            data_file,format='lammps-data',
            Z_of_type = {1: 3, 2: 14, 3: 15, 4: 16} # 1,2,3,4 : Li Si P S
        )
        atoms.wrap() # ensure all atoms are inside the unit cell
        s = dpdata.System(atoms,fmt='ase/structure')
        ms.append(s)

for poscar_folder in poscar_list:
    poscar_files = glob.glob(
        os.path.join(RESOURCE_DIR, poscar_folder,'**','*.POSCAR'), recursive=True
    )
    for poscar_file in poscar_files:
        atoms = ase_read(
            poscar_file,format='vasp'
        )
        atoms.wrap()
        s = dpdata.System(atoms,fmt='ase/structure')
        ms.append(s)
print("Found These Structures:")
print(ms)

# save to EXPORT_TO folder
if not os.path.exists(EXPORT_TO):
    os.makedirs(EXPORT_TO)
for s in ms:
    # get category name
    atom_names = s.data['atom_names']
    atom_numbs = s.data['atom_numbs']
    name = [f'{a}{b}' for a, b in zip(atom_names, atom_numbs) if b > 0]
    name = ''.join(name)
    nframes = s.get_nframes()
    for i in range(nframes):
        s.to(
            'vasp/poscar',
            file_name=os.path.join(EXPORT_TO, f"{name}_{i}.poscar"),
            frame_idx=i)
print("All Structures Saved to", EXPORT_TO)