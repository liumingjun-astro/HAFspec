# HAFspec: 1D Monte Carlo radiative transfer code for calculating spectra from hot accretion flow
# Version: 7.0 (2026-07-02)
# Author: Mingjun Liu (mjliu@bao.ac.cn), Yilong Wang (wangyilong@nao.cas.cn)
# National Astronomical Observatories, Chinese Academy of Sciences

import main_cal

# Input parameters
m = 1e8  # The mass of accreting star scaled in solar mass
X = 0.75  # Hydrogen mass fraction
Y = 0.25  # Helium mass fraction
Z = [0]  # The mass fraction of mental
A_Z = [0]  # The atomic number of mental

# Control method
nu_min = 1.0e14  # The minimum of photon energy, in unit of Hz, default value is 1.0e14
nu_max = 1.0e21  # The maximum of photon energy, in unit of Hz, default value is 1.0e21
bins = 200  # Initial number of frequency bins, used to set the target resolution
photons = 1000000  # The number of super-photons for Monte Carlo method (~1e4 is suggested)
error = 1e-6  # The error of calculation

# File setting
path = '.../input_file_path/'  # The path of input file
keyword = 'user.dat'  # The common words in the name of input file
fig_format = 'jpg'  # Picture format

if __name__ == "__main__":
    main_cal.run_spec()
