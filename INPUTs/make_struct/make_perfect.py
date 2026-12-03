import numpy as np
import copy
from numpy import pi

from mylammps.inputs.data import lmpData, lmpBox
a = 2.8553120
ff_elements = ["Fe", "P"]
atomic_masses=[55.845, 30.974]
fname = "bcc.POSCAR"
atom_style = "atomic"
basedata = lmpData.from_POSCAR(fname, atom_style)
supercell = [10, 10, 10]
thisdata = basedata.make_supercell(supercell)
thisdata.scale_data(a)
thisdata.assert_force_field(ff_elements, atomic_masses=atomic_masses)
thisdata.to_file("perfect.dat")