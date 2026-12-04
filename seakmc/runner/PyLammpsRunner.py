import os
import numpy as np
import ctypes
from monty.io import zopen

from lammps import lammps
from seakmc.input.Input import export_Keys

__author__ = "Tao Liang"
__copyright__ = "Copyright 2021"
__version__ = "1.0"
__maintainer__ = "Tao Liang"
__email__ = "xhtliang120@gmail.com"
__date__ = "October 7th, 2021"

Valid_GPU_args = ["-k", "-kokkos", "-sf", "-suffix", "-pk", "-package"]
class PyLammpsRunner(object):
    def __init__(self, sett, subprocess=False):
        self.name = 'pylammps'
        self.sett = sett
        self.bin = None
        self.subprocess = subprocess
        self.dynmat = "dynmat.dat"
        self.input_file = "in.lammps"
        # State for reusing the neighbor list across small dimer steps
        self.reuse_nl = self.is_reuse_neighbor_list()
        self._sps_ready = False
        self._sps_prev = None

        if isinstance(self.sett.potential['Path2Pot'], str):
            self.path_to_pot = self.sett.potential['Path2Pot']
        else:
            self.path_to_pot = os.getcwd()

        if isinstance(self.sett.potential["FileName"], str):
            if not os.path.isfile(os.path.join(self.path_to_pot, self.sett.potential["FileName"])):
                print(f"Cannot find {os.path.join(self.path_to_pot, self.sett.potential['FileName'])} !")
                quit()

    def init_binary(self, comm=None, Screen=False, Log=False, **kwargs):
        args = []
        if not Screen: args = ["-screen", "none"]
        if isinstance(Log, str):
            args += ["-log", Log]
        else:
            args += ["-log", "none"]

        if isinstance(kwargs, dict):
            for key in kwargs:
                if key in Valid_GPU_args:
                    val = kwargs[key]
                    args.append(key)
                    if isinstance(val, str):
                        vs = val.split(",")
                        for v in vs:
                            args.append(v.strip())
                else:
                    args.append(str(val))
        self.bin = lammps(cmdargs=args)

    def run_runner(self, purpose, data, thiscolor, nactive=None, thisExports=None, comm=None):

        purpose = purpose.upper()
        #nproc_task = self.get_nproc_task(purpose)
        nproc_task = 1
        self.this_path = os.getcwd()
        self.relative_path = "Runner_" + str(thiscolor)

        data.to_lammps_data(self.relative_path + "/tmp0.dat", to_atom_style=True, distance=12)
        rinputs = self.preparation(purpose, data, thiscolor, nactive=nactive,
                                   thisExports=thisExports, nproc=nproc_task)

        errormsg = ""
        isValid = True
        total_energy = 0.0
        relaxed_coords = []

        total_energy, relaxed_coords = self.execute_runner(rinputs)

        if total_energy is None or relaxed_coords is None:
            isValid = False
            errormsg = (f"Error on running PYLAMMPS - "
                        f"purpose: {purpose} datatype:{type(data)} thiscolor: {thiscolor} nactive:{nactive}!")

        return [total_energy, relaxed_coords, isValid, errormsg]

    def init_spsearch_runner(self, data, thiscolor, nactive):
        purpose = "SPS"
        #nproc_task = self.get_nproc_task(purpose)
        nproc_task = 1
        self.this_path = os.getcwd()
        self.relative_path = "Runner_" + str(thiscolor)

        data.to_lammps_data(self.relative_path + "/tmp0.dat", to_atom_style=True, distance=12)
        rinputs = self.preparation(purpose, data, thiscolor, nactive=nactive, nproc=nproc_task)

        errormsg = ""
        isValid = True
        total_energy = 0.0
        relaxed_coords = []
        GPU_args = self.sett.force_evaluator["GPU"]

        total_energy, relaxed_coords = self.execute_runner(rinputs)

        if total_energy is None or relaxed_coords is None:
            isValid = False
            errormsg = f"Error on initializing PYLAMMPS!"
            errormsg += ("\n" +
                         f"Job - purpose: {purpose} datatype:{type(data)} thiscolor: {thiscolor} nactive:{nactive}!")
        else:
            # The first force call of each search is always a full setup.
            self._sps_ready = self.reuse_nl
            self._sps_prev = None
        return [total_energy, [], isValid, errormsg]

    def is_reuse_neighbor_list(self):
        """Whether to reuse the LAMMPS neighbor list across small dimer steps.

        ReuseNeighborList in spsearch/force_evaluator: True (default) or False, for any
        interatomic potential.
        """
        try:
            opt = self.sett.spsearch["force_evaluator"].get("ReuseNeighborList", True)
        except (AttributeError, KeyError, TypeError):
            return False
        if isinstance(opt, str):
            return opt.strip().upper() != "FALSE"
        return bool(opt)

    def get_spsearch_forces(self, coords, data, thiscolor, nactive):
        purpose = "SPS"
        errormsg = ""
        isValid = True
        total_energy = 0.0
        forces = []
        x = np.ascontiguousarray(coords, dtype=np.float64).reshape(-1, 3)
        try:
            if self.is_small_step(x):
                total_energy, forces = self.small_step_forces(x)
            else:
                xflat = x.flatten()
                c_float_p = ctypes.POINTER(ctypes.c_double)
                x_p = xflat.ctypes.data_as(c_float_p)
                self.bin.scatter_atoms("x", 1, 3, x_p)
                self.bin.command("run   0")
                #encalc = self.bin.extract_compute("av_pe", LMP_STYLE_GLOBAL, LMP_TYPE_SCALAR)
                total_energy = self.bin.get_thermo("etotal")
                forces = self.bin.gather_atoms("f", 1, 3)
                forces = np.ctypeslib.as_array(forces)
            if self._sps_ready: self._sps_prev = x.copy()
        except:
            isValid = False
            self._sps_ready = False
            self._sps_prev = None
            errormsg = f"Error on getting forces from PYLAMMPS!"
            errormsg += ("\n" +
                         f"Job - purpose: {purpose} datatype:{type(data)} thiscolor: {thiscolor} nactive:{nactive}!")
        return [total_energy, forces, isValid, errormsg]

    def is_small_step(self, x):
        """A small step: neighbor-list reuse is on, the previous call of this search is known,
        no coordinate moved by more than MaxDisp4ReuseNL since then, and LAMMPS runs on one rank."""
        if not self._sps_ready or self._sps_prev is None or self._sps_prev.shape != x.shape:
            return False
        if self.bin.extract_setting("world_size") != 1:
            return False
        maxdisp = self.sett.spsearch["force_evaluator"].get("MaxDisp4ReuseNL", 0.25)
        return np.max(np.absolute(x - self._sps_prev)) <= maxdisp

    def small_step_forces(self, x):
        """Move the atoms by their displacement since the previous call, written in place
        through the LAMMPS position pointer, then run one step without setup. LAMMPS keeps the
        neighbor list and rebuilds it only when its own check (neigh_modify check yes) asks."""
        disp = x - self._sps_prev
        nlocal = self.bin.extract_global("nlocal")
        tags = self.bin.numpy.extract_atom("id")[:nlocal]
        xlocal = self.bin.numpy.extract_atom("x")[:nlocal]
        xlocal += disp[tags - 1]
        self.bin.command("run 1 pre no post no")
        total_energy = self.bin.get_thermo("etotal")
        # atoms may be reordered on a neighbor-list rebuild, so map forces by atom ID again
        nlocal = self.bin.extract_global("nlocal")
        tags = self.bin.numpy.extract_atom("id")[:nlocal]
        forces = np.empty_like(x)
        forces[tags - 1] = self.bin.numpy.extract_atom("f")[:nlocal]
        return total_energy, forces.ravel()

    def execute_runner(self, rinputs):
        self._sps_ready = False
        self._sps_prev = None
        try:
            self.bin.command("clear")
            self.bin.file(self.relative_path + "/" + self.input_file)
            self.bin.command("run 0")
            etotal = self.bin.get_thermo("etotal")
            coords = self.bin.gather_atoms("x", 1, 3)
            coords = np.ctypeslib.as_array(coords)
        except:
            etotal = None
            coords = None
        return etotal, coords

    def preparation(self, purpose, data, thiscolor, nactive=None, thisExports=None, nproc=1):
        purpose = purpose.upper()
        if nactive is None:
            try:
                nactive = data.nactive
            except:
                nactive = data.natoms
        if purpose == "DATAMD":
            if isinstance(self.sett.data["RinputMD"], str):
                rinputs = self.modify_input_script(self.sett.data["RinputMD"], thiscolor, nactive)
            else:
                rinputs = self.get_default_inputs(purpose, data, thiscolor, nactive)
        elif purpose == "DATAMD0":
            if isinstance(self.sett.data["RinputMD0"], str):
                rinputs = self.modify_input_script(self.sett.data["RinputMD0"], thiscolor, nactive)
            else:
                rinputs = self.get_default_inputs(purpose, data, thiscolor, nactive)
        elif purpose == "DATAOPT" or purpose == "DATARELAX":
            if isinstance(self.sett.data["RinputOpt"], str):
                rinputs = self.modify_input_script(self.sett.data["RinputOpt"], thiscolor, nactive)
            else:
                rinputs = self.get_default_inputs(purpose, data, thiscolor, nactive)
        elif purpose == "DATATDB":
            if isinstance(self.sett.force_evaluator["TrialDisps2Basin"]["Rinput4TDB"], str):
                rinputs = self.modify_input_script(self.sett.force_evaluator["TrialDisps2Basin"]["Rinput4TDB"], thiscolor, nactive)
                rinputs = self.ImportValue4RinputOpt(rinputs, purpose, thisExports)
            else:
                rinputs = self.get_default_inputs(purpose, data, thiscolor, nactive)
        elif purpose == "MD0" or "RECAL" in purpose:
            if isinstance(self.sett.force_evaluator["RinputMD0"], str):
                rinputs = self.modify_input_script(self.sett.force_evaluator["RinputMD0"], thiscolor, nactive)
            else:
                rinputs = self.get_default_inputs(purpose, data, thiscolor, nactive)
        elif purpose == "OPT" or purpose == "RELAX":
            if isinstance(self.sett.force_evaluator["RinputOpt"], str):
                rinputs = self.modify_input_script(self.sett.force_evaluator["RinputOpt"], thiscolor, nactive)
                rinputs = self.ImportValue4RinputOpt(rinputs, purpose, thisExports)
            else:
                rinputs = self.get_default_inputs(purpose, data, thiscolor, nactive)
        elif purpose == "SPSDYNMAT" or purpose == "DYNMAT":
            if isinstance(self.sett.spsearch["force_evaluator"]["RinputDM"], str):
                rinputs = self.modify_input_script(self.sett.spsearch["force_evaluator"]["RinputDM"], thiscolor,
                                                   nactive)
            else:
                rinputs = self.get_default_inputs(purpose, data, thiscolor, nactive)
        elif purpose == "SPS":
            if isinstance(self.sett.spsearch["force_evaluator"]["Rinput"], str):
                rinputs = self.modify_input_script(self.sett.spsearch["force_evaluator"]["Rinput"], thiscolor, nactive)
                # small steps rely on LAMMPS checking the neighbor list every step
                if self.reuse_nl: rinputs.append("neigh_modify every 1 delay 0 check yes")
            else:
                rinputs = self.get_default_inputs(purpose, data, thiscolor, nactive)
        elif purpose == "SPSOPT" or purpose == "SPSRELAX":
            if isinstance(self.sett.spsearch["force_evaluator"]["RinputOpt"], str):
                rinputs = self.modify_input_script(self.sett.spsearch["force_evaluator"]["RinputOpt"], thiscolor,
                                                   nactive)
            else:
                rinputs = self.get_default_inputs(purpose, data, thiscolor, nactive)

        if os.path.isfile(self.relative_path + "/" + self.input_file):
            os.remove(self.relative_path + "/" + self.input_file)
        with zopen(self.relative_path + "/" + self.input_file, "wt", encoding="utf-8") as f:
            f.write("\n".join(rinputs) + "\n")
        return rinputs

    def get_default_inputs(self, purpose, data, thiscolor, nactive):
        def get_fixtypes_lines(lines, FixTypes_dict):
            for fixtype in FixTypes_dict:
                thisFixAxes = FixTypes_dict[fixtype]
                lines.append("group gfixt%d type %d" % (fixtype, fixtype))
                lines.append("group gfixt%d intersect gfixt%d gactive" % (fixtype, fixtype))
                lines.append("group gactive subtract gactive gfixt%d" % fixtype)
                forcestr = ""
                for i in range(3):
                    if i in thisFixAxes:
                        forcestr += " 0.0"
                    else:
                        forcestr += " NULL"
                lines.append("fix ffix%d gfixt%d setforce %s" % (fixtype, fixtype, forcestr))
            return lines

        lines = []
        lines.append("units         %s" % (self.sett.data["units"]))
        lines.append("dimension     %d" % (self.sett.data["dimension"]))
        lines.append("atom_style    %s" % (self.sett.data["atom_style_after"]))
        lines.append("atom_modify   %s" % "map array")

        if "SPS" in purpose or "DYNMAT" in purpose:
            lines.append("boundary      %s" % (self.sett.active_volume["boundary"]))
            if isinstance(self.sett.spsearch["force_evaluator"]["partition"], str):
                lines.append("partition      %s" % (self.sett.spsearch["force_evaluator"]["partition"]))
            if isinstance(self.sett.spsearch["force_evaluator"]["processors"], str):
                lines.append("processors     %s" % (self.sett.spsearch["force_evaluator"]["processors"]))
        else:
            lines.append("boundary      %s" % (self.sett.data["boundary"]))
            if isinstance(self.sett.force_evaluator["partition"], str):
                lines.append("partition      %s" % (self.sett.force_evaluator["partition"]))
            if isinstance(self.sett.force_evaluator["processors"], str):
                lines.append("processors     %s" % (self.sett.force_evaluator["processors"]))

        if self.sett.potential["OpenKIM"]["OpenKIM"]:
            lines.append("kim init    %s" % (self.sett.potential["OpenKIM"]["kim_init"]))
        else:
            lines.append("pair_style    %s" % (self.sett.potential["pair_style"]))
        lines.append("read_data     Runner_" + str(thiscolor) + "/tmp0.dat")

        se = ""
        for i in range(len(self.sett.potential["species"])):
            se += self.sett.potential["species"][i] + " "
        if self.sett.potential["OpenKIM"]["OpenKIM"]:
            lines.append("kim interactions    %s" % (self.sett.potential["OpenKIM"]["kim_interaction"]))
            if isinstance(self.sett.potential["OpenKIM"]["kim_param"], str):
                lines.append("kim param    %s" % (self.sett.potential["OpenKIM"]["kim_param"]))
        else:
            if isinstance(self.sett.potential["pair_coeff"], str):
                lines.append("pair_coeff    %s" % (self.sett.potential["pair_coeff"]))
            elif isinstance(self.sett.potential["pair_coeff"], list):
                for line in self.sett.potential["pair_coeff"]:
                    lines.append("pair_coeff    %s" % (line))
            elif isinstance(self.sett.potential["FileName"], str):
                f = os.path.join(self.path_to_pot, self.sett.potential["FileName"])
                line = "pair_coeff    *  *  " + f + "  " + se
                lines.append(line)

        lines.append("neighbor 2.0 bin")
        lines.append("neigh_modify every 1 delay 0 check yes")
        lines.append("timestep    %f" % (self.sett.force_evaluator["timestep"]))
        lines.append("compute     pe  all pe")
        lines.append("compute     ke  all ke")

        if purpose == "DATAMD":
            lines.append("fix 1 all  nvt   temp  300.0  300.0   100.0")
            lines.append("run     %d" % (self.sett.force_evaluator["NSteps4Relax"]))
            #lines.append("print   etotal=$(pe+ke)")
            lines.append("write_data     Runner_" + str(thiscolor) + "/tmp1.dat")
        elif "MD0" in purpose or "RECAL" in purpose:
            lines.append("fix 1 all  nvt   temp  300.0  300.0   100.0")
            lines.append("run     0")
            #lines.append("print   etotal=$(pe+ke)")
            #lines.append("write_data     Runner_" + str(thiscolor)+"/tmp1.dat")

        elif "DYNMAT" in purpose:
            lines.append("group        gactive id <= %d" % nactive)
            if self.sett.spsearch["FixTypes_dict"] is not None:
                lines = get_fixtypes_lines(lines, self.sett.spsearch["FixTypes_dict"])
            lines.append("dynamical_matrix gactive regular %f file %s " %
                         (self.sett.dynamic_matrix["displacement"], "Runner_" + str(thiscolor) + "/" + self.dynmat))
            lines.append("run   0")
            #lines.append("print   etotal=$(pe+ke)")

        elif purpose == "SPS":
            lines.append("group        gactive id <= %d" % nactive)
            lines.append("group        gfixed subtract all gactive")
            if self.sett.spsearch["FixTypes_dict"] is not None:
                lines = get_fixtypes_lines(lines, self.sett.spsearch["FixTypes_dict"])
            lines.append("fix          freeze gfixed setforce 0.0 0.0 0.0")
            if self.reuse_nl:
                lines.append("neighbor     %f bin" % (self.sett.spsearch["force_evaluator"].get("Skin4ReuseNL", 0.5)))
                lines.append("thermo_style custom step etotal")
            lines.append("run    0")
            #lines.append("print   etotal=$(pe+ke)")

        elif purpose == "SPSOPT" or purpose == "SPSRELAX":
            Steps = self.sett.force_evaluator["NSteps4Relax"]
            EnTol = self.sett.spsearch["force_evaluator"]["EnTol4Relax"]
            FTol = self.sett.spsearch["force_evaluator"]["FTol4Relax"]
            lines.append("group        gactive id <= %d" % nactive)
            lines.append("group        gfixed subtract all gactive")
            if self.sett.spsearch["FixTypes_dict"] is not None:
                lines = get_fixtypes_lines(lines, self.sett.spsearch["FixTypes_dict"])
            lines.append("fix          freeze gfixed setforce 0.0 0.0 0.0")
            lines.append("min_style    %s" % (self.sett.spsearch["force_evaluator"]["Style4Relax"]))
            lines.append("minimize     %g %g %d   %d" % (EnTol, FTol, max(100, int(Steps / 10)), Steps))
            if self.sett.spsearch["LocalRelax"]["InitTemp4Opt"] > self.sett.spsearch["LocalRelax"]["TargetTemp4NVT"]:
                t0 = self.sett.spsearch["LocalRelax"]["InitTemp4Opt"]
                t = self.sett.spsearch["LocalRelax"]["TargetTemp4NVT"]
                lines.append("velocity     gactive create %f 10 dist uniform" % t0)
                lines.append("fix 1nvt all nvt   temp  %f  %f   %f " % (t, t, 0.33 * t0))
                lines.append("run %d" % (self.sett.spsearch["LocalRelax"]["NVTSteps4Opt"]))
                lines.append("unfix 1nvt")
                lines.append("minimize     %g %g %d  %d" % (EnTol, FTol, max(100, int(Steps / 10)), Steps))
            #lines.append("run    0")
            #lines.append("print   etotal=$(pe+ke)")
        else:
            Steps = self.sett.force_evaluator["NSteps4Relax"]
            EnTol = self.sett.force_evaluator["EnTol4Relax"]
            FTol = self.sett.force_evaluator["FTol4Relax"]
            Style = self.sett.force_evaluator["Style4Relax"]
            if purpose == "OPT" or purpose == "RELAX":
                BoxRelax = self.sett.force_evaluator["Relaxation"]["BoxRelax"]
            else:
                BoxRelax = self.sett.data["BoxRelax"]
            if BoxRelax:
                lines.append("fix fbox all box/relax iso 1.0 vmax 0.001")
                # LAMMPS fix box/relax works only with cg and sd (fire, quickmin and hftn give an error)
                if Style not in ("cg", "sd"):
                    Style = "cg"
            lines.append("min_style    %s" % (Style))
            lines.append("minimize  %g %g %d   %d" % (EnTol, FTol, max(100, int(Steps / 10)), Steps))
            if (self.sett.force_evaluator["Relaxation"]["InitTemp4Opt"] >
                    self.sett.force_evaluator["Relaxation"]["TargetTemp4NVT"]):
                lines.append("velocity     all create %f 10 dist uniform" %
                             (self.sett.force_evaluator["Relaxation"]["InitTemp4Opt"]))
                t = self.sett.force_evaluator["Relaxation"]["TargetTemp4NVT"]
                lines.append("fix 1nvt all nvt   temp  %f  %f   %f " %
                             (t, t, 0.33 * self.sett.force_evaluator["Relaxation"]["InitTemp4Opt"]))
                lines.append("run %d" % (self.sett.force_evaluator["Relaxation"]["NVTSteps4Opt"]))
                lines.append("unfix 1nvt")
                lines.append("minimize     %g %g %d  %d" % (EnTol, FTol, max(100, int(Steps / 10)), Steps))
            lines.append("run    0")
            #lines.append("print   etotal=$(pe+ke)")
            lines.append("write_data     Runner_" + str(thiscolor) + "/tmp1.dat")
        return lines

    def get_nproc_task(self, purpose):
        if "SPS" in purpose or "DYNMAT" in purpose:
            nproc_task = self.sett.spsearch['force_evaluator']['nproc']
        elif purpose == "MD0" or "RECAL" in purpose:
            nproc_task = self.sett.force_evaluator['nproc4ReCal']
        else:
            nproc_task = self.sett.force_evaluator['nproc']
        return nproc_task

    def modify_input_script(self, input_file, thiscolor, nactive):
        with open(input_file, "r") as f:
            lines = f.readlines()
        for i in range(len(lines)):
            lines[i] = lines[i].strip()
            if "read_data " == lines[i][0:10]:
                lines[i] = "read_data    " + "Runner_" + str(thiscolor) + "/tmp0.dat"
            if "dump " == lines[i][0:5]:
                thislines = list(filter(None, list(map(lambda strings: strings.strip(), lines[i].split(" ")))))
                if "/" in thislines[5]:
                    str5 = thislines[5].split("/")
                    thislines[5] = "Runner_" + str(thiscolor) + "/" + str5[-1]
                else:
                    thislines[5] = "Runner_" + str(thiscolor) + "/" + thislines[5]
                line = thislines[0]
                for j in range(1, len(thislines)):
                    line += " " + thislines[j]
                lines[i] = line
            if "dynamical_matrix " == lines[i][0:17]:
                lines[i] = "dynamical_matrix gactive regular %f file %s " % (
                self.sett.dynamic_matrix["displacement"], "Runner_" + str(thiscolor) + "/" + self.dynmat)
            if "write_data " == lines[i][0:11]:
                lines[i] = "write_data    " + "Runner_" + str(thiscolor) + "/tmp1.dat"
            if "group " == lines[i][0:6] and " id <= " in lines[i]:
                thislines = lines[i].split("id <= ")
                lattlines = list(filter(None, list(map(lambda strings: strings.strip(), thislines[1].split(" ")))))
                lattlines[0] = str(nactive)
                line = thislines[0] + " id <="
                for j in range(0, len(lattlines)):
                    line += " " + lattlines[j]
                lines[i] = line
        return lines

    def ImportValue4RinputOpt(self, rinputs, purpose, thisExports=None):
        isValid = True
        if purpose == "DATATDB":
            KEYS = self.sett.force_evaluator["TrialDisps2Basin"]["Keys4ImportValue4RinputTDB"]
            if len(KEYS) == 0:
                isValid = False
        elif purpose == "OPT" or purpose == "RELAX":
            if not self.sett.force_evaluator['ImportValue4RinputOpt']:
                isValid = False
            else:
                KEYS = self.sett.force_evaluator['Keys4ImportValue4RinputOpt']
        else:
            isValid = False

        if thisExports is None:
            isValid = False
        elif len(thisExports) == 0:
            isValid = False

        if isValid:
            InKeys = []
            InVals = []
            n = len(KEYS)

            for i in range(n):
                thiskeys = KEYS[i]
                m = len(thiskeys)
                if m == 2:
                    if thiskeys[1] in thisExports.keys():
                        InKeys.append(thiskeys[0])
                        InVals.append(thisExports[thiskeys[1]])

            n = len(InKeys)
            for i in range(len(rinputs)):
                line = rinputs[i]
                for ik in range(n):
                    key = InKeys[ik]
                    istart = line.find(key)
                    if istart != -1:
                        thislines = line.split(key)
                        afters = list(filter(None, list(map(lambda strings: strings.strip(), thislines[1].split(" ")))))
                        na = len(afters)
                        if istart == 0:
                            newline = key + " " + str(InVals[ik])
                        else:
                            newline = thislines[0] + " " + key + " " + str(InVals[ik])
                        if na > 1:
                            for j in range(1, na):
                                newline += " " + afters[j]
                        rinputs[i] = newline
            return rinputs
        else:
            return rinputs

    def close(self):
        try:
            self.bin.close()
        except:
            pass
