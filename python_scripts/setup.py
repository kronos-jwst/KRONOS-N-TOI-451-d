import argparse
import numpy as np
from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive

__all__ = ["ParseConfigFile"]

class CustomArgumentParser(argparse.ArgumentParser):
    def convert_arg_line_to_args(self, arg_line):
        line = arg_line.strip()
        if not line or line.startswith('#'):
            return []
        return [line]


class ParseConfigFile(object):
    def __init__(self, file=None):

        if file is not None:
            self.file = file if file.startswith('@') else f"@{file}"
        else:
            self.file = None

        self.parser = CustomArgumentParser(fromfile_prefix_chars='@')
        self._register_arguments()
        self._check_system_parameters()

    @staticmethod
    def _convert_string_to_list(var):
        var = var.replace("[","")
        var = var.replace("]","")
        split = var.split(",")
        return np.array([float(i) for i in split])

    @staticmethod
    def _convert_to_bool(var):
        v = str(var).strip().lower()
        if v in ("1", "true", "yes", "y", "t"):
            return True
        if v in ("0", "false", "no", "n", "f"):
            return False

    def _register_arguments(self):
        self.parser.add_argument("--stellar_spectra", type=str, required=True)
        self.parser.add_argument("--input_path", type=str, required=True)
        self.parser.add_argument("--output_path", type=str, required=True)
        self.parser.add_argument("--target", type=str, required=True)
        self.parser.add_argument("--mission", type=str, default='JWST')
        self.parser.add_argument("--inst", type=str, default='nrs1')
        self.parser.add_argument("--mode", type=str, required=True)
        self.parser.add_argument("--resolution", type=int, default=50)
        self.parser.add_argument("--jitter", type=self._convert_to_bool, default=0)
        self.parser.add_argument("--use_gp", type=self._convert_to_bool, default=0)
        self.parser.add_argument("--poly_order", type=int, default=2)   # baseline polynomial order (0 = constant, 2 = quadratic)
        self.parser.add_argument("--sce_gaussians",type=self._convert_to_bool, default=0)
        self.parser.add_argument("--nplanets", type=int, required=True)
        self.parser.add_argument("--m_star", type=self._convert_string_to_list, required=True)
        self.parser.add_argument("--r_star", type=self._convert_string_to_list, required=True)
        self.parser.add_argument("--p_rot", type=self._convert_string_to_list, default=100.0)

        for i in range(10):
            self.parser.add_argument(f"--planet_letter_{i+1}", type=str)
            for key in ['t0', 'b', 'per', 'rp', 't14']:
                self.parser.add_argument(f"--{key}_{i+1}",
                                         type=self._convert_string_to_list)

        self.parser.add_argument("--tune", type=int, default=300)
        self.parser.add_argument("--draws", type=int, default=3000)
        self.parser.add_argument("--ncores", type=int, default=1)
        self.parser.add_argument("--nchains", type=int, default=5)

        self.parser.add_argument("--version", type=int)
        self.parser.add_argument("--savefig", type=self._convert_to_bool, default=1)

        if self.file is not None:
            args = self.parser.parse_args([self.file])
        else:
            args = self.parser.parse_args()

        self.__dict__.update(vars(args))


    def _check_system_parameters(self):
        # This function is meant to catch when planet parameters are not passed in
        sr = None

        missing = [f"--planet_letter_{i+1}" for i in range(self.nplanets)
                   if getattr(self, f"planet_letter_{i+1}") is None
                   ]

        if missing:
            self.parser.error(f"the following arguments are required for nplanets={self.nplanets}: {', '.join(missing)}")

        #sr = NasaExoplanetArchive.query_object(self.target)
        #print("I will finish writing this functionality soon.")


if __name__ == "__main__":
    config = ParseConfigFile()
