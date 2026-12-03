import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

import os
import sys
import corner
import pymc3 as pm
import arviz as az
import exoplanet as xo
import pymc3_ext as pmx
from astropy.io import fits
import aesara_theano_fallback.tensor as tt
from celerite2.theano import terms, GaussianProcess

import astropy.units as u
from astropy.time import Time
import astropy.constants as c

from setup import ParseConfigFile
from plot import plot_wlc

import warnings
warnings.filterwarnings('ignore')

np.random.seed(1004)

__all__ = ['FitTransits']


class FitTransits(object):
    """
    This class only works with outputs in the format from ExoTEDRF.
    """
    def __init__(self, config_file):

        self.config = ParseConfigFile(config_file)
        self.define_output_file_prefix()
        self.combine_all_planet_parameters()

        self.wave_bins = None


    def define_output_file_prefix(self):
        self.fileprefix = "{0}_{1}_wlc_fit_v{2:02d}_{3}".format(self.config.target,
                                                                self.config.mission,
                                                                self.config.version,
                                                                self.config.inst)
        return

    def combine_all_planet_parameters(self):
        """
        Creates arrays of planet parameters to fit. This is necessary for
        running `exoplanet`.
        """
        self.t0s     = np.zeros((self.config.nplanets, 2))
        self.periods = np.zeros((self.config.nplanets, 2))
        self.rps     = np.zeros((self.config.nplanets, 2))
        self.t14s    = np.zeros((self.config.nplanets, 2))
        self.impacts = np.zeros((self.config.nplanets, 2))

        for i in range(self.config.nplanets):
            self.t0s[i]     = getattr(self.config, f"t0_{i+1}")
            self.periods[i] = getattr(self.config, f"per_{i+1}")
            self.rps[i]     = getattr(self.config, f"rp_{i+1}")
            self.t14s[i]    = getattr(self.config, f"t14_{i+1}")
            self.impacts[i] = getattr(self.config, f"b_{i+1}")

        depths = (self.rps[:,0] * u.Rearth) / (self.config.r_star[0] * u.Rsun)
        self.depths = 1e3 * (depths.decompose()**2.0).value   # plain floats, units = ppt

        self.rsun_to_rearth = (c.R_sun / c.R_earth).decompose().value

        return

    @staticmethod
    def _define_flux_and_err(flux, flux_err, mask):
        f = np.nansum(flux[:,mask], axis=1)
        e = np.sqrt(np.nansum(flux_err[:,mask]**2.0, axis=1))
        return f, e

    @staticmethod
    def _set_norm_mask(time, flux, regions):
        if regions is None:
            norm = np.nanmedian(flux)
        else:
            norm = np.nanmedian(flux[(time < regions[0]) | (time > regions[1])])
        return norm

    @staticmethod
    def _convert_to_ppm(flux, flux_err, norm):
        flux = ((flux / norm) - 1.0) * 1e3
        flux_err = (flux_err / norm) * 1e3
        return flux, flux_err

    def create_light_curves(self, time, wavelength, flux, flux_err,
                            set_norm_time, wavemin=None, wavemax=None):
        """
        Creates the light curves. If `wavemin=None` and `wavemax=None`, this
        function will default create the white light curve.
        """
        if (wavemin is not None) and (wavemax is not None):
            mask_nans = np.isfinite( (wavelength == True) &
                                     (wavelength >= wavemin) &
                                     (wavelength <  wavemax)
                                   )
        else:
            mask_nans = np.isfinite(wavelength) == True

        f, e = self._define_flux_and_err(flux, flux_err, mask_nans)
        norm = self._set_norm_mask(time, f, set_norm_time)
        lc, lc_e = self._convert_to_ppm(f, e, norm)
        return f, e, lc, lc_e, wavelength[mask_nans]

    def calculate_expected_t0(self):
        # Setup the exoplanet fit ------------------
        t0_expected = np.zeros(self.config.nplanets)

        for i in range(self.config.nplanets):
            expected_transit_times = xo.orbits.ttv.compute_expected_transit_times(self.time.min(),
                                                                                  self.time.max(),
                                                                                  self.periods[i,0],
                                                                                  self.t0s[i,0])
            t0_expected[i] = np.array([tts[0] for tts in expected_transit_times])

        self.t0_expected = t0_expected
        return

    def set_data(self, set_norm_time=None):
        """
        set_norm_time : list, np.ndarray
           Array of length 2 that sets the time right before transit ingress
           and time right after transit egress to normalize the light curve to.
           E.g. if transit midpoint happens at 1 and has a duration of 1, the
           user should define `set_norm_time = [0.25, 0.1.75]`.
        """
        self.set_norm_time = set_norm_time

        hdu = fits.open(os.path.join(self.config.input_path,
                                     self.config.stellar_spectra))

        f, e, lc, lc_e, w = self.create_light_curves(hdu[-1].data,
                                                     hdu[1].data,
                                                     hdu[3].data,
                                                     hdu[4].data,
                                                     set_norm_time)

        data = {'time': hdu[-1].data,
                'wave': w,
                'flux': f,
                'flux_err': e,
                'wlc': lc,
                'wlc_err': lc_e}

        data = {k: np.asarray(v, dtype=np.float64) for k, v in data.items()}
        for key, value in data.items():
            setattr(self, key, value)

        ###############################
        # Only run this function if   #
        # the observations are NIRISS #
        #         SUBSTRIP256         #
        ###############################
        if self.config.inst.lower() == 'soss':
            self.key2 = 'order2'

            f, e, lc, lc_e, w = self.create_light_curves(hdu[-1].data,
                                                         hdu[1].data,
                                                         hdu[7].data,
                                                         hdu[8].data,
                                                         set_norm_time)

            data = {f'time_{self.key2}': hdu[-1].data,
                    f'wave_{self.key2}': w,
                    f'flux_{self.key2}': f,
                    f'flux_err_{self.key2}': e,
                    f'wlc_{self.key2}': lc,
                    f'wlc_err_{self.key2}': lc_e}

            data = {k: np.asarray(v, dtype=np.float64) for k, v in data.items()}
            for key, value in data.items():
                setattr(self, key, value)

        hdu.close()

        # Calculate expected mid-transit time(s) ----------------
        self.calculate_expected_t0()

        # Calculate exposure time from the observations ----------------
        self.texp = np.nanmedian(np.diff(getattr(self, "time")))
        return


    def bin_wave_at_resolution(self, R=50):
        """
        Function that bins input wavelengths and transit depths (or any other
        observable, like flux) to a given resolution `R`. Useful for binning transit
        depths down to a target resolution on a transit spectrum. Function taken
        from `juliet`.
        """
        # Sort wavelengths from lowest to highest:
        idx = np.argsort(self.wave)
        ww = self.wave[idx]

        # Prepare output arrays:
        wout = np.array([])
        oncall = False

        # Loop over all (ordered) wavelengths:
        for i in range(len(ww)):

            if not oncall:
                # If we are in a given bin, initialize it:
                current_wavs = np.array([ww[i]])
                oncall = True

            else:
                # On a given bin, append next wavelength/depth:
                current_wavs = np.append(current_wavs, ww[i])
                # Calculate current mean R:
                current_R = np.mean(current_wavs) / np.abs(current_wavs[0] - current_wavs[-1])
                # If the current set of wavs/depths is below or at the target
                #    resolution, stop and move to next bin:
                if current_R <= R:
                    wout = np.append(wout, np.mean(current_wavs))
                    oncall = False
        wout = np.append(wout, [ww.min(), ww.max()])

        self.wave_bins = wout
        return

    def bin_spectra_at_resolution(self, R=50):

        if self.wave_bins is None:
            self.bin_wave_at_resolution(R=R)

        spec_lc     = np.zeros((len(self.wave_bins)-1, len(self.time)))
        spec_lc_err = np.zeros(spec_lc.shape)

        for i in range(len(self.wave_bins)-1):

            outputs = self.create_light_curves(self.time, self.wavelength,
                                               self.flux, self.flux_err,
                                               self.set_norm_time,
                                               wavemin=self.wave_bins[i],
                                               wavemax=self.wave_bins[i+1]):


#########################
### COME BACK TO HERE ###
#########################

ft = FitTransits("v1298taud_niriss.config")
ft.set_data()

plot_wlc(ft.time, ft.wlc,
         ft.wlc_err, ft.t0_expected, ft.fileprefix, ft.config,
         lc2=ft.wlc_order2, lc_err2=ft.wlc_err_order2)
plt.show()

ft.bin_at_resolution(R=50)
sys.exit()





# define the transit model -----------------
def depth_duration_model(x, y, yerr, use_gp=config.use_gp, starting_map=None,
                         poly_order=config.poly_order):
    """Transit + polynomial baseline + SHO Gaussian Process, all in ppt.

    The out-of-transit baseline is modeled in two pieces:
      * a polynomial of order `poly_order` in scaled time,
            mean + trend[0]*xs + trend[1]*xs**2 + ... + trend[n-1]*xs**n,
        with xs = time rescaled to [-1, 1], for the slow, visit-long trend
        (e.g. stellar rotation, which at P_rot ~ 5 d is smooth over a
        7.5 hr visit and can't be constrained by a GP). poly_order = 0 is a
        constant, 1 linear, 2 quadratic (the default), 3 cubic, ...; and
      * a stochastically-driven SHO GP for correlated noise on
        ~minutes-to-hours timescales (granulation, detector systematics).
    The GP is the *only* likelihood: it is conditioned on the residuals
    y - (transit + baseline).
    """
    x_ref   = 0.5 * (x.min() + x.max())
    x_scale = 0.5 * (x.max() - x.min())
    xs      = (x - x_ref) / x_scale
    if poly_order < 0:
        raise ValueError(f"poly_order must be >= 0, got {poly_order}")
    # columns xs, xs**2, ..., xs**poly_order; the constant term is `mean` below
    A       = np.vstack([xs**k for k in range(1, poly_order + 1)]).T if poly_order > 0 else None

    with pm.Model() as model:

        # Stellar / limb darkening ---------------------------------------
        BoundedNormal = pm.Bound(pm.Normal, lower=0, upper=3)
        r_star        = BoundedNormal("r_star", mu=config.r_star[0], sd=config.r_star[1])
        m_star        = BoundedNormal("m_star", mu=config.m_star[0], sd=config.m_star[1])
        u1            = pm.Uniform("u1", lower=0.0, upper=1.0)
        u2            = pm.Uniform("u2", lower=0.0, upper=1.0)
        star          = xo.LimbDarkLightCurve(u1=u1, u2=u2)

        # Planet -------------------------------------------------------
        if starting_map is None:
            #b  = pm.Uniform("b", lower=0.0, upper=1.0, shape=config.nplanets,
            #                testval=IMPACTS[:,0])
            b = pm.Normal("b", mu=IMPACTS[:,0], sigma=IMPACTS[:,1], shape=config.nplanets)
            t0 = pm.Normal("t0", mu=T0_EXPECTED, sigma=T0S[:,1], shape=config.nplanets)

            log_period   = pm.Normal("log_period", mu=np.log(PERIODS[:,0]), sigma=PERIODS[:,1], shape=config.nplanets)
            log_depth    = pm.Normal("log_depth", mu=np.log(DEPTHS), sigma=1.0, shape=config.nplanets)
            log_duration = pm.Normal("log_duration", mu=np.log(T14S[:,0]), sigma=0.1, shape=config.nplanets)

        else:
            b = pm.Normal("b", mu=starting_map["b"], sigma=IMPACTS[:,1], shape=config.nplanets)
            t0 = pm.Normal("t0", mu=starting_map["t0"], sigma=T0S[:,1], shape=config.nplanets)
            log_period = pm.Normal("log_period", mu=starting_map["log_period"], sigma=PERIODS[:,1], shape=config.nplanets)
            log_depth = pm.Normal("log_depth", mu=starting_map["log_depth"], sigma=1.0, shape=config.nplanets)
            log_duration = pm.Normal("log_duration", mu=starting_map["log_duration"], sigma=0.006, shape=config.nplanets)

        duration = pm.Deterministic("duration", tt.exp(log_duration))
        period   = pm.Deterministic("period", tt.exp(log_period))
        ror      = pm.Deterministic("ror", star.get_ror_from_approx_transit_depth(
                                        1e-3 * tt.exp(log_depth), b))
        r_pl      = pm.Deterministic("r_pl", ror * r_star)
        r_pl_rade = pm.Deterministic("r_pl_rade", r_pl * RSUN_TO_REARTH)

        # Passing ror makes `duration` the full T14
        orbit = xo.orbits.SimpleTransitOrbit(
                    period=period,
                    duration=duration,
                    t0=t0,
                    b=b,
                    r_star=r_star,
                    ror=ror)

        light_curves = 1e3 * star.get_light_curve(orbit=orbit, r=r_pl, t=x, texp=TEXP)
        transit      = pm.math.sum(light_curves, axis=-1)

        # Baseline: polynomial of order poly_order in scaled time (ppt) --
        mean = pm.Normal("mean", mu=0.0, sd=1.0)
        if poly_order > 0:
            trend = pm.Normal("trend", mu=0.0, sd=1.0, shape=poly_order)
            bkg   = mean + tt.dot(A, trend)
            baseline_vars = [mean, trend]
        else:
            bkg   = mean * tt.ones_like(tt.as_tensor_variable(x))
            baseline_vars = [mean]

        resid = y - transit - bkg

        # White noise: reported errors plus a fitted jitter -------------
        if config.jitter:
            log_sigma_jit = pm.Normal("log_sigma_jit", mu=np.log(0.1 * np.median(yerr)), sd=5.0)
            yerr_tot = tt.sqrt(yerr**2 + tt.exp(2 * log_sigma_jit))
        else:
            yerr_tot = tt.sqrt(yerr**2)

        if config.use_gp:
            # SHO GP for correlated noise -------------------------------
            # rho is the characteristic timescale in days. The prior
            # centers on ~30 min; the upper bound (visit length) keeps the
            # GP from turning into a second, degenerate long-term trend.
            log_sigma_sho = pm.Normal("log_sigma_sho", mu=np.log(np.median(yerr)), sd=5.0)
            log_rho_sho   = pm.Bound(pm.Normal, upper=np.log(x.max() - x.min()))(
                                "log_rho_sho", mu=np.log(0.02), sd=2.0)

            kernel = terms.SHOTerm(sigma=tt.exp(log_sigma_sho),
                                   rho=tt.exp(log_rho_sho),
                                   Q=1.0 / np.sqrt(2.0))

            gp = GaussianProcess(kernel, t=x, yerr=yerr_tot)
            gp.marginal("obs", observed=resid)   # the one and only likelihood
            gp_pred = gp.predict(resid)
        else:
            # No GP: independent Gaussian (white) noise around
            # transit + polynomial baseline
            pm.Normal("obs", mu=transit + bkg, sd=yerr_tot, observed=y)
            gp_pred = tt.zeros_like(resid)

        # Optimization: baseline -> transit -> (GP noise) -> everything -----
        # Fitting the transit before freeing the GP stops the GP from
        # "explaining" the transit dip on the first pass.
        map_soln = model.test_point

        if config.jitter:
            map_soln = pmx.optimize(start=map_soln, vars=baseline_vars + [log_sigma_jit])
        else:
            map_soln = pmx.optimize(start=map_soln, vars=baseline_vars)

        map_soln = pmx.optimize(start=map_soln, vars=[log_depth, log_duration, b, t0])

        if config.use_gp:
            if config.jitter:
                map_soln = pmx.optimize(start=map_soln, vars=[log_sigma_sho, log_rho_sho, log_sigma_jit])
            else:
                map_soln = pmx.optimize(start=map_soln, vars=[log_sigma_sho, log_rho_sho])

        map_soln = pmx.optimize(start=map_soln, vars=baseline_vars + [log_depth, log_duration, b, t0])
        map_soln = pmx.optimize(start=map_soln)

        extras = dict(zip(
            ["light_curves", "bkg", "gp_pred", "yerr"],
            pmx.eval_in_model([light_curves, bkg, gp_pred, yerr_tot], map_soln)))
        extras["use_gp"] = use_gp

        return model, map_soln, extras, orbit

# Run the model (the white light curves are already in ppt from _set_data)
x1, y1, e1 = soss1['time'][good_soss1], soss1['wlc'][good_soss1], soss1['wlc_err'][good_soss1]
#x2, y2, e2 = soss2['time'][good_soss2], soss2['wlc'][good_soss2], soss2['wlc_err'][good_soss2]

model1, map_soln1, extras1, orbit1 = depth_duration_model(x1, y1, e1)
#model2, map_soln2, extras2, orbit2 = depth_duration_model(x2, y2, e2, starting_map=map_soln1)


# Plot the results
def plot_light_curve(soln, extras, x, y, yerr, title):
    print(extras["light_curves"].shape)

    transit = np.sum(extras["light_curves"], axis=-1)
    baseline = extras["bkg"] + extras["gp_pred"]   # out-of-transit systematics model

    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(10, 10), sharex=True)

    # Raw data with the full model and the baseline (trend + GP) alone
    ax = axes[0]
    ax.errorbar(x, y, yerr=yerr, fmt=".k", alpha=0.3, ms=2, lw=0.5, rasterized=True)
    ax.plot(x, extras["bkg"], color="C2", lw=1.5, label=f"order-{config.poly_order} polynomial trend")
    if extras["use_gp"]:
        ax.plot(x, baseline, color="C1", lw=1, label="trend + GP")

    for i in range(config.nplanets):
        label = getattr(config, f"planet_letter_{i+1}")
        ax.plot(x, extras["light_curves"][:,i]+extras["bkg"], c=colors[i], label=f"Planet {label}")

    ax.plot(x, baseline + transit, color="C0", lw=1.5, label="full model")
    ax.legend(fontsize=10, loc=3)
    ax.set_ylabel("Relative flux [ppt]")
    ax.set_title(title + ("  (trend + GP)" if extras["use_gp"] else "  (trend only, no GP)"))

    # Detrended data with the transit model
    ax = axes[1]
    for i in range(10):
        tmid = getattr(config, f"tmid_{i+1}")
        if tmid is not None:
            ax.axvline(tmid, c=colors[i])
    ax.errorbar(x, y - baseline, yerr=yerr, fmt=".k", alpha=0.3, ms=2, lw=0.5, rasterized=True)
    ax.plot(x, transit, color="C0", lw=1.5, label="transit model")
    ax.legend(fontsize=10, loc=3)
    ax.set_ylabel("De-trended flux [ppt]")

    # Residuals
    ax = axes[2]
    ax.errorbar(x, y - baseline - transit, yerr=yerr, fmt=".k", alpha=0.3, ms=2, lw=0.5, rasterized=True)
    ax.axhline(0, color="#aaaaaa", lw=1)
    ax.set_ylabel("Residuals [ppt]")
    ax.set_xlabel("MJD [days]")
    if config.savefig:
        plt.savefig(os.path.join(config.output_path, FILEPREFIX+"_"+title+"_lightcurves.png"),
                    dpi=300, bbox_inches='tight')
    else:
        plt.show()
    #plt.savefig(FILEPREFIX+"_lightcurve.png", dpi=300, bbox_inches='tight')

    return


_ = plot_light_curve(map_soln1, extras1, x1, y1, e1, "soss1")
#_ = plot_light_curve(map_soln2, extras2, x2, y2, e2, "soss2")

sys.exit()

print(np.random.randint(0, 999999, config.nchains))

with model1:
  trace1 = pmx.sample(tune=config.tune,
                      draws=config.draws,
                      start=map_soln1,
                      chains=config.nchains,
                      cores=config.ncores,
                      return_inferencedata=True,
                      random_seed=list(np.random.randint(0, 999999, config.nchains)))

az.summary(trace1).to_csv(os.path.join(config.output_path, FILEPREFIX + '_soss_order1_wlc_summary.csv'))
trace1.to_dataframe().to_csv(os.path.join(config.output_path, FILEPREFIX + '_soss_order1_wlc_trace.csv'))

"""
with model2:
  trace2 = pmx.sample(tune=config.tune,
                      draws=config.draws,
                      start=map_soln2,
                      chains=config.nchains,
                      cores=config.ncores,
                      return_inferencedata=True,
                      random_seed=list(np.random.randint(0, 999999, config.nchains)))

az.summary(trace2).to_csv(os.path.join(config.output_path, FILEPREFIX + '_soss_order2_wlc_summary.csv'))
trace2.to_dataframe().to_csv(os.path.join(config.output_path, FILEPREFIX + '_soss_order2_wlc_trace.csv'))
"""

# Make the corner plot ---------------
_ = corner.corner(trace1)

if config.savefig:
    plt.savefig(os.path.join(config.output_path, FILEPREFIX+"_soss_order1_wlc_corner.png"),
                dpi=300, bbox_inches="tight")
else:
    plt.show()

"""
_ = corner.corner(trace2)

if config.savefig:
    plt.savefig(os.path.join(config.output_path, FILEPREFIX+"_soss_order2_wlc_corner.png"),
                dpi=300, bbox_inches="tight")
else:
    plt.show()
"""
