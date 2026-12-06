import os
import sys
import dynesty
import numpy as np
from pathlib import Path
from astropy.io import fits
from astropy import units as u
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import norm
from dynesty import utils as dyfunc
from speclib import Spectrum, get_profile, list_instrument_profiles, SpectralGrid

import warnings
warnings.filterwarnings("ignore")

__all__ = ["SpectrumFit"]

class SpectrumFit(object):
    def __init__(self, x, y, yerr, distance,
                 flux_unit=u.erg/u.cm**2/u.micron/u.s, wave_unit=u.micron):

        # u.Quantity attaches the unit to plain arrays and converts arrays
        # that already carry compatible units (instead of squaring them).
        self.x           = u.Quantity(x, wave_unit)    # wavelength
        self.y           = u.Quantity(y, flux_unit)    # flux
        self.yerr        = u.Quantity(yerr, flux_unit) # flux error
        self.distance    = distance * u.pc  # distance in parsecs

        self.wave_unit = wave_unit
        self.flux_unit = flux_unit


    def prior_transform(self, u):
        """ Unit cube -> physical parameters (this is the prior). """
        x = np.empty_like(u)

        for i, key in enumerate(self.free_keys):
            p = self.theta[key]
            a, b = p['bounds']
            dist = p['distribution'].lower()

            # a = lo; b = hi. define the lower limit as a and the upper limit as b
            if dist == 'uniform':
                x[i] = a + (b - a) * u[i]

            # a = mu; b = sigma. define a gaussian normal prior
            elif dist == 'normal':
                x[i] = norm.ppf(u[i], loc=a, scale=b)

            else:
                raise ValueError(f"{p['distribution']} prior not implemented.")

        return x


    def set_values(self, params):
        """ Define the value of the parameter that is updated in the NestedSampler. """
        for key, val in zip(self.free_keys, params):
            self.theta[key]['value'] = val


    def define_value(self, key):
        """ Defines the values for the SpectralGrid """
        if self.init_theta[key]['distribution'].lower() == 'fixed':
            val = self.init_theta[key]['bounds'] + 0.0
            return val - 0.01, val + 0.01

        elif self.init_theta[key]['distribution'].lower() == 'uniform':
            return self.init_theta[key]['bounds'][0] + 0.0, self.init_theta[key]['bounds'][1] + 0.0

        elif self.init_theta[key]['distribution'].lower() == 'normal':
            mu  = self.init_theta[key]['bounds'][0] + 0.0
            std = self.init_theta[key]['bounds'][1] + 0.0
            return mu-std, mu+std

        return("Prior not implemented.")


    def define_spectral_grid(self, theta, grid_name="newera_jwst",
                             co_ratio=0.5, mode="jwst/niriss/soss/order1", interpolate=True):

        if ('dt_hot' in theta) != ('f_hot' in theta):
            raise ValueError("Give both `dt_hot` and `f_hot` in theta, or neither.")
        self.fit_hot = 'f_hot' in theta

        self.init_theta  = copy.deepcopy(theta) # keeps a copy of the initial input parameters
        self.theta       = copy.deepcopy(theta)
        self.co_ratio    = co_ratio
        self.mode        = mode
        self.grid_name   = grid_name
        self.interpolate = interpolate

        # sets fixed parameters
        for key, p in self.theta.items():
            if p['distribution'].lower() == 'fixed':
                p['value'] = p['bounds']

        # define the logg, metallicity grid
        logg_lo, logg_up  = self.define_value(key='logg')
        feH_lo, feH_up    = self.define_value(key='feh')

        # define the temperature grid. this only works for normal dist. on t_phot
        mu, std = self.init_theta['t_phot']['bounds']
        nsig   = 5.0

        # if fitting hot component
        dt_hot_max = np.nanmax(self.init_theta['dt_hot']['bounds']) if self.fit_hot else 0.0

        teff_bds = (mu - nsig*std - np.nanmax(self.init_theta['dt_spot']['bounds']),
                    mu + nsig*std + dt_hot_max)

        grid = SpectralGrid(teff_bds = teff_bds,
                            logg_bds = (logg_lo, logg_up),
                            metallicity_bds = (feH_lo, feH_up),
                            model_grid = grid_name,
                            co_ratio = co_ratio
                            )

        self.grid     = grid
        self.grid_obs = grid.observed_by(mode, wavelength=self.x, on_invalid="nan")

        self.free_keys = [k for k,p in self.theta.items() if p['distribution'].lower() != 'fixed']
        self.ndim      = len(self.free_keys)
        return


    def calculate_scale(self, rstar):
        """ Calculate the scaling relation for the model spectrum. """
        scale = (rstar * u.Rsun)**2.0 / self.distance**2.0
        return scale.decompose()


    def component_flux(self, temp):
        """ Generate the flux of one temperature component. """
        flux = self.grid_obs.get_flux(temp, self.theta['logg']['value'],
                                      metallicity=self.theta['feh']['value'],
                                      interpolate=self.interpolate)
        return flux.to(self.flux_unit)


    @staticmethod
    def offsets_to_temperatures(t_phot, dt_spot, dt_hot):
        """ Returns t_spot and t_hot. """
        return t_phot - dt_spot, t_phot + dt_hot


    def component_temperatures(self):
        """ Current (t_spot, t_phot, t_hot) built from t_phot, dt_spot, dt_hot. """
        t_phot = self.theta['t_phot']['value'] + 0.0

        dt_hot = self.theta['dt_hot']['value'] if self.fit_hot else 0.0

        t_spot, t_hot = self.offsets_to_temperatures(
            t_phot, self.theta['dt_spot']['value'], dt_hot)
        return t_spot, t_phot, t_hot


    def model_flux(self):
        """ Generate the composite model spectrum.

        Returns ``None`` (rejected) when ``f_spot + f_hot > 1``, i.e. when the
        photosphere fraction ``f_phot = 1 - f_spot - f_hot`` would be negative,
        or when any component temperature falls outside the loaded model grid.
        The latter truncates the temperature priors to the grid range rather
        than extrapolating the models beyond it.
        """
        fspot = self.theta['f_spot']['value'] + 0.0

        fhot  = self.theta['f_hot']['value'] + 0.0 if self.fit_hot else 0.0

        if fspot + fhot > 1.0:
            return None
        fphot = max(1.0 - fspot - fhot, 0.0)

        t_spot, t_phot, t_hot = self.component_temperatures()
        t_lo, t_hi = self.grid_obs.teff_bds

        if not (t_lo <= t_spot and t_hot <= t_hi and t_lo <= t_phot <= t_hi):
            return None

        comp1 = fspot * self.component_flux(t_spot)
        comp2 = fphot * self.component_flux(t_phot)
        model = comp1 + comp2

        if self.fit_hot:
            comp3 = fhot  * self.component_flux(t_hot)
            model = model + comp3

        scale = self.calculate_scale(self.theta['radius']['value'])

        return model * scale.value


    def log_likelihood(self):
        """ Defines the log likelihood. """
        model = self.model_flux()

        # forbidden fractions or off-grid temperature
        if model is None:
            return -np.inf

        model = model.to_value(self.flux_unit)
        y     = self.y.to_value(self.flux_unit)
        yerr  = self.yerr.to_value(self.flux_unit)

        sigma2 = yerr**2.0 + model**2.0 * np.exp(2.0 * self.theta['log_f']['value'])

        term1  = np.log(2 * np.pi * sigma2)
        fit    = (y - model)**2.0 / sigma2

        return -0.5 * np.nansum(term1 + fit)


    def dynesty_loglike(self, params):
        """ Log likelihood for the dynesty fit. """
        self.set_values(params)
        logl = self.log_likelihood()
        return logl if np.isfinite(logl) else -1e300
