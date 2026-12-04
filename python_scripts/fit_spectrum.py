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
    def __init__(self, x, y, yerr, distance, logg, feh, theta,
                 mode='jwst/niriss/soss/order1',
                 grid='newera_jwst', co_ratio=0.5, interpolate=True,
                 flux_unit=u.erg/u.cm**2/u.micron/u.s, wave_unit=u.micron):

        # u.Quantity attaches the unit to plain arrays and converts arrays
        # that already carry compatible units (instead of squaring them).
        self.x           = u.Quantity(x, wave_unit)    # wavelength
        self.y           = u.Quantity(y, flux_unit)    # flux
        self.yerr        = u.Quantity(yerr, flux_unit) # flux error
        self.init_theta  = theta # this is saved for posterity
        self.logg        = logg  # log(g) of the host star
        self.feh         = feh   # metallicity of the host star
        self.theta       = theta # this is adjusted during the fit
        self.distance    = distance * u.pc  # distance in parsecs
        self.mode        = mode
        self.grid        = grid
        self.co_ratio    = co_ratio
        self.labels      = list(theta.keys())
        self.interpolate = interpolate

        self.wave_unit = wave_unit
        self.flux_unit = flux_unit

        self._define_spectral_grid()


    def _define_spectral_grid(self):
        grid = SpectralGrid(teff_bds = (2000.0, 5000.0),
                            logg_bds = (4.5, 5.0),
                            metallicity_bds = (-0.5, 0.5),
                            model_grid = self.grid,
                            co_ratio = self.co_ratio
                            )
        self.grid = grid
        return


    def calculate_scale(self, rstar):
        """ Calculate the scaling relation for the model spectrum. """
        scale = (rstar * u.Rsun)**2.0 / self.distance**2.0
        return scale.decompose()


    def component_flux(self, temp):
        """ Generate the flux of one temperature component. """
        model = self.grid.get_spectrum(temp, self.logg, metallicity=self.feh,
                                       interpolate=self.interpolate)
        output = model.observed_by(self.mode, wavelength=self.x,
                                   on_invalid="nan")
        return output.flux.to(self.flux_unit)


    def model_flux(self):
        """ Generate the composite model spectrum. """
        fspot = self.theta['f_spot']['value'] + 0.0
        fphot = 1.0 - fspot

        comp1 = fspot * self.component_flux(self.theta['t_spot']['value'])
        comp2 = fphot * self.component_flux(self.theta['t_phot']['value'])

        scale = self.calculate_scale(self.theta['radius']['value'])

        return (comp1 + comp2) * scale.value

    def uniform_dist(self, val, lo, hi):
        """ Uniform prior. """
        if lo < val < hi:
            return 0.0
        return -np.inf


    def normal_dist(self, val, mu, std):
        """ Normal distribution. """
        term1 = 1.0 / np.sqrt(2.0 * np.pi * std**2.0)
        exp   = (val - mu)**2.0 / (2.0 * std**2.0)
        return term1 * np.exp(-exp)


    def log_likelihood(self):
        """ Defines the log likelihood. """
        # Work in plain floats (in self.flux_unit): np.log needs a dimensionless
        # argument, and the variance carries (flux unit)**2.
        model = self.model_flux().to_value(self.flux_unit)
        y     = self.y.to_value(self.flux_unit)
        yerr  = self.yerr.to_value(self.flux_unit)

        yerr_inflated = yerr**2.0 + model**2.0 * np.exp(2*self.theta['jit']['value'])

        val = -0.5 * np.nansum( (y-model)**2.0 / yerr_inflated + np.log(yerr_inflated))
        return val


    def log_prior(self):
        """ Defines the log priors. """
        logp = 0.0

        for key in self.theta.keys():
            if self.theta[key]['distribution'] == 'normal':
                logp += normal_dist(self.theta[key]['value'],
                                    self.theta[key]['bounds'][0],
                                    self.theta[key]['bounds'][1])

            elif self.theta[key]['distribution'] == 'uniform':
                logp += uniform_dist(self.theta[key]['value'],
                                     self.theta[key]['bounds'][0],
                                     self.theta[key]['bounds'][1])

            else:
                return('Only `normal` and `uniform` priors are implemented.')
        return logp


    def log_probability(self):
        """ Log probability function. """
        lp = self.log_prior
        if not np.isfinite(lp):
            return -np.inf
        return lp + self.log_likelihood()


    # ------------------------------------------------------------------
    # Nested sampling with dynesty
    # ------------------------------------------------------------------
    _SAMPLED_DISTRIBUTIONS = ('uniform', 'normal')

    @property
    def free_labels(self):
        """ Names of the sampled parameters, in sampling order. """
        return [key for key in self.labels
                if self.theta[key]['distribution'] in self._SAMPLED_DISTRIBUTIONS]


    def set_theta(self, params):
        """ Write a parameter vector into ``self.theta[key]['value']``.

        Sampled parameters take their values from ``params`` (ordered as
        ``free_labels``); ``fixed`` parameters take their ``bounds`` value.
        """
        for key in self.labels:
            if self.theta[key]['distribution'] == 'fixed':
                self.theta[key]['value'] = self.theta[key]['bounds']
        for key, val in zip(self.free_labels, params):
            self.theta[key]['value'] = float(val)
        return


    def prior_transform(self, u):
        """ Map the dynesty unit cube onto the priors defined in ``theta``.

        ``uniform`` bounds are [lo, hi]; ``normal`` bounds are [mean, std].
        This is the same prior as ``log_prior``, expressed as the inverse
        cumulative distribution that nested sampling requires.
        """
        params = np.empty(len(self.free_labels))
        for i, key in enumerate(self.free_labels):
            lo_or_mu, hi_or_std = self.theta[key]['bounds']
            if self.theta[key]['distribution'] == 'uniform':
                params[i] = lo_or_mu + u[i] * (hi_or_std - lo_or_mu)
            else:
                params[i] = norm.ppf(u[i], loc=lo_or_mu, scale=hi_or_std)
        return params


    def dynesty_log_likelihood(self, params):
        """ Log likelihood for dynesty: set ``theta`` then call ``log_likelihood``.

        The priors are applied by ``prior_transform``, so ``log_prior`` is not
        added here (that would count them twice).
        """
        self.set_theta(params)
        logl = self.log_likelihood()
        logl = float(np.asarray(getattr(logl, 'value', logl)))
        if np.isnan(logl):
            raise ValueError('log_likelihood returned NaN for '
                             f'{dict(zip(self.free_labels, params))}')
        return logl


    def run_dynesty(self, nlive=500, dlogz=0.1, bound='multi', sample='auto',
                    rstate=None, print_progress=True, **sampler_kwargs):
        """ Run ``dynesty.NestedSampler`` over the free parameters in ``theta``.

        Extra keyword arguments are passed to ``dynesty.NestedSampler``.
        The sampler and results are stored as ``self.sampler`` and
        ``self.results``; the results are also returned.
        """
        for key in self.labels:
            dist = self.theta[key]['distribution']
            if dist not in self._SAMPLED_DISTRIBUTIONS + ('fixed',):
                raise ValueError(f"Unsupported distribution '{dist}' for '{key}'. "
                                 "Use 'uniform', 'normal' or 'fixed'.")
        if not self.free_labels:
            raise ValueError('theta has no free (uniform or normal) parameters.')
        if rstate is None:
            rstate = np.random.default_rng()

        self.sampler = dynesty.NestedSampler(self.dynesty_log_likelihood,
                                             self.prior_transform,
                                             len(self.free_labels),
                                             nlive=nlive, bound=bound,
                                             sample=sample, rstate=rstate,
                                             **sampler_kwargs)
        self.sampler.run_nested(dlogz=dlogz, print_progress=print_progress)
        self.results = self.sampler.results
        return self.results


    def posterior_samples(self):
        """ Equally weighted posterior samples, columns ordered as ``free_labels``. """
        weights = np.exp(self.results.logwt - self.results.logz[-1])
        return dyfunc.resample_equal(self.results.samples, weights)


    def summarize(self, percentiles=(16, 50, 84)):
        """ Posterior percentiles for each free parameter, plus ln(evidence). """
        samples = self.posterior_samples()
        summary = {key: np.percentile(samples[:, i], percentiles)
                   for i, key in enumerate(self.free_labels)}
        summary['logz'] = (self.results.logz[-1], self.results.logzerr[-1])
        return summary
