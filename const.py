# Mathematical constant
gamma_E = 0.5772156649015329  # Euler constant

# Physical Constants (Martin Harwit, 2006, Astrophysical Concepts, Appendix B)
c = 2.998 * 10 ** 10  # Speed of light, cm s^-1
h = 6.626 * 10 ** -27  # Planck constant, erg s
h_si = 6.626 * 10 ** -34  # Planck constant, J s
G = 6.674 * 10 ** -8  # Gravitational constant, erg cm g^-2
e = 4.803 * 10 ** -10  # Electron charge, esu
e_si = 1.6022 * 10 ** - 19  # Electron charge, c
m_e = 9.1094 * 10 ** -28  # Mass of electron, g
m_p = 1.6726 * 10 ** -24  # Mass of proton, g
m_n = 1.6749 * 10 ** -24  # Mass of neutron, g
m_H = 1.6735 * 10 ** -24  # Mass of hydrogen atom, g
m_u = 1.6605 * 10 ** -24  # Atomic mass unit, g
r_e = 2.818 * 10 ** -13  # Classical electron radius, cm
N_A = 6.0221 * 10 ** 23  # Avogadro's number
k = 1.3807 * 10 ** -16  # Boltzmann constant, erg K^-1
sigma_T = 6.652 * 10 ** -25  # Thomson scattering cross-section, cm^-2
sigma = 5.670 * 10 ** -5  # Stefan_Boltzmann constant, erg cm^-2 K^-4 s^-1
a_rad = 7.566 * 10 ** -15  # Radiation density constant, erg cm^-3 K^-4
alpha_f = 7.29735 * 10 ** -3  # Fine structure constant

# Astronomical Constants (Martin Harwit, 2006, Astrophysical Concepts, Appendix B)
yr = 3.156 * 10 ** 7  # Year, s
AU = 1.49598 * 10 ** 13  # Astronomical unit, cm
pc = 3.086 * 10 ** 18  # Parsec, cm
m_solar = 1.989 * 10 ** 33  # Solar mass, g
r_solar = 6.957 * 10 ** 10  # Solar radius, cm
l_solar = 3.845 * 10 ** 33  # Solar luminosity, erg s^-1
T_CMB = 2.725  # Cosmic microwave background temperature, K
eta_eff = 0.1  # Accretion efficiency factor
lnLambda = 20  # Coulomb logarithm
k_0 = 10 ** -6  # Thermal conductivity, erg s^-1 cm^-1 K^-7/2
b_br = 10 ** -26.56  # Coefficient of bremsstrahlung radiation flux, g cm^5 s^-3 K^-1/2
conv_Hz_keV = 1000 * e_si / h_si  # nu / conv_Hz_keV from Hz to keV

# Chemical Constants
# Relative atomic mass (0-118)
m_a = [1, 1.008, 4.003, 6.941, 9.012, 10.81, 12.01, 14.01, 16., 19., 20.18, 22.99, 24.31, 26.98, 28.09, 30.97, 32.06,
       35.45, 39.95, 39.1, 40.08, 44.96, 47.87, 50.94, 52., 54.94, 55.85, 58.93, 58.69, 63.55, 65.39, 69.72, 72.64,
       74.92, 78.96, 79.9, 83.8, 85.47, 87.62, 88.91, 91.22, 92.91, 95.96, 98., 101.1, 102.9, 106.4, 107.9, 112.4,
       114.8, 118.7, 121.8, 127.6, 126.9, 131.3, 133., 137.3, 139., 140., 141., 144., 145., 150.5, 152., 157., 159.,
       162.5, 165., 167., 169., 173., 175., 178.5, 181., 184., 186., 190., 192., 195., 197., 200.6, 204.5, 207., 209.,
       209., 210., 222., 223., 226., 227., 232., 231., 238., 237., 244., 243., 247., 247., 251., 252., 257., 258., 259.,
       260., 261, 262, 263, 264, 265, 266, 269, 272, 277, 286, 289, 289, 293, 294, 294]

# Grid parameters for the mean free path lookup table
# log10(T)  ranges from 0 to 15, with T in K
# log10(nu) ranges from 0 to 30, with nu in Hz

MFP_DENSITY = 10  # Number of intervals per decade

MFP_SHAPE = (
    15 * MFP_DENSITY + 1,
    30 * MFP_DENSITY + 1
)
