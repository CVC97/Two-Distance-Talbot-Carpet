import numpy as np
import matplotlib.pyplot as plt
from scipy import constants
import torch

from hotopy.holo import FresnelTFPropagator, Tikhonov, Constraints
from hotopy.image import get_lattice, remove_outliers
from hotopy.utils import fftfreqn

from xraylib import Refractive_Index 




class TwoDistanceCarpet:
	def __init__(self, energy = 10, pixel_size = 3.76e-6, z_det = 5.2):
		# xray parameters
		self.eph = energy
		self.lam = constants.h*constants.c / (energy*1000*constants.electron_volt)
		self.k = 2 * np.pi / self.lam

		# setup parameters
		self.pxy = pixel_size
		self.zdet = z_det
		self.zlat = 1 / 3 * self.zdet
		self.zobj = 2 / 3 * self.zdet

		# lattice parameters
		self.d = 8.5e-6							# thickness: 8.5 microns
		self.duty_cycle = 1.0 / 3				# duty cycle: 1/3
		self.g = 10e-6							# lattice constant: 10 microns
		self.b = self.duty_cycle * self.g		# line width

		material = "Si"							# material: silicon
		material_density = 2.33     			# silicon
		nc = Refractive_Index(material, self.eph, material_density)#21.5)         
		self.beta = nc.imag
		self.delta = 1 - nc.real



	# prints absorption and phase shift of the lattice as sanity check
	def lattice_induces(self):
		absorption = 1-np.exp(-2*self.beta*self.k*self.d)       # added a factor 2 here
		phase_shift = self.delta*self.k*self.d

		print(f"absorption: {round(absorption*100, 2)}%")
		print(f"phase shift: {round(phase_shift/np.pi, 4)} x pi")



	# (re) setting the positions
	def set_lattice(self, z_lattice):
		self.zlat = z_lattice

	def set_object(self, z_object):
		self.zobj = z_object

	def set_detector(self, z_detector):
		self.zdet = z_detector



	# returning the (magnified) lattice
	def get_lattice_at_object(self, nx = 1024, print_visibility = True):
		# effective geometry
		M = self.zobj / self.zlat										# magnification lattice-object
		M_object = self.zdet / self.zobj                                # magnification object-detector
		pxy_eff_object = self.pxy / M_object					        # effective pixel size at object plane
		pxy_eff = pxy_eff_object / M                                    # effective pixel size
		F_eff = 1/M * pxy_eff_object**2 / self.lam / (self.zobj-self.zlat)	# effective fresnel number
		FOV = pxy_eff * nx										        # field of view
		# grid
		x = np.linspace(-0.5, 0.5, nx) * FOV
		xy = np.meshgrid(x, x, indexing = "ij")
		# lattice
		lattice = get_lattice(xy, self.g, self.b)
		# object transmission function
		grid_array = np.abs(lattice-1)
		o_lattice = np.exp((1j*self.delta+self.beta)*(-grid_array)*self.d*self.k)
		# propagation
		U_01_prop = FresnelTFPropagator(grid_array.shape, F_eff, npad = 1, device = 'cuda')
		U1 = U_01_prop(o_lattice)
		lattice_at_object = np.abs(U1)**2
		# print visibility
		if print_visibility:
			# V_window = (nx * self.g / M)
			V_min = np.min(lattice_at_object)
			V_max = np.max(lattice_at_object)
			V = (V_max - V_min) / (V_max + V_min)
			print(f"visibility: {V*100}%")
		return lattice_at_object


	def get_lattice_at_detector(self, nx = 1024, print_visibility = True):
		# effective geometry
		M = self.zdet / self.zlat										# magnification
		pxy_eff = self.pxy / M									        # effective pixel size
		F_eff = 1/M * self.pxy**2 / self.lam / (self.zdet-self.zlat)	# effective fresnel number
		FOV = pxy_eff * nx										        # field of view
		# grid
		x = np.linspace(-0.5, 0.5, nx) * FOV
		xy = np.meshgrid(x, x, indexing = "ij")
		# lattice
		lattice = get_lattice(xy, self.g, self.b)
		# object transmission function
		grid_array = np.abs(lattice-1)
		o_lattice = np.exp((1j*self.delta+self.beta)*(-grid_array)*self.d*self.k)
		# propagation
		U_01_prop = FresnelTFPropagator(grid_array.shape, F_eff, npad = 1, device = 'cuda')
		U1 = U_01_prop(o_lattice)
		lattice_at_detector = np.abs(U1)**2
		# print visibility
		if print_visibility:
			# V_window = (nx * self.g / M)
			V_min = np.min(lattice_at_detector)
			V_max = np.max(lattice_at_detector)
			V = (V_max - V_min) / (V_max + V_min)
			print(f"visibility: {V*100}%")
		return lattice_at_detector