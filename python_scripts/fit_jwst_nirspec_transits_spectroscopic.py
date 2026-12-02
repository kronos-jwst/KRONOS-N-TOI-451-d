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
from astropy.table import Table
from lightkurve.search import search_lightcurve
import aesara_theano_fallback.tensor as tt
from celerite2.theano import terms, GaussianProcess

import astropy.units as u
from astropy.time import Time
import astropy.constants as c

from setup import ParseConfigFile

import warnings
warnings.filterwarnings('ignore')

np.random.seed(1004)

# Set some parameters ----------------------
config = ParseConfigFile("toi451d_nirspec.config")

# Load the TESS data -----------------------
OUTPUTDIR  = os.path.join(config.output_path, "R{0}".format(config.resolution))
KEY_FMT    = 'spec_bin_{0:03d}'

FILEPREFIX = "{0}_{1}_fit_v{2:02d}_{3}_R{4}".format(config.target,
                                                    config.mission,
                                                    config.version,
                                                    config.inst,
                                                    config.resolution)
FILEPREFIX += "_bin{0:02d}"

wlc_fits = Table.read(os.path.join(config.input_path,
                                   'exoplanet_fit_v00_{0}_wlc_trace.csv'.format(config.inst)),
                      format='csv')

T0      = np.array(np.nanmedian(wlc_fits["('posterior', 't0[0]', 0)"]))
PERIOD  = np.array(np.nanmedian(wlc_fits["('posterior', 'period[0]', 0)"]))
T14     = np.array(np.nanmedian(wlc_fits["('posterior', 'duration[0]', 0)"]))
RP      = np.array(np.nanmedian(wlc_fits["('posterior', 'r_pl_rade[0]', 0)"]))
B       = np.array(np.nanmedian(wlc_fits["('posterior', 'b[0]', 0)"]))

M_STAR = np.array(np.nanmedian(wlc_fits["('posterior', 'm_star')"]))
R_STAR = np.array(np.nanmedian(wlc_fits["('posterior', 'r_star')"]))

if config.use_gp:
    print(wlc_fits.colnames)
    LOG_SIGMA_SHO = np.array(np.nanmedian(wlc_fits["('posterior', 'log_sigma_sho')"]))
    LOG_RHO_SHO   = np.array(np.nanmedian(wlc_fits["('posterior', 'log_rho_sho')"]))

DEPTH  = (RP * u.Rearth) / (R_STAR * u.Rsun)
DEPTH  = 1e3 * (DEPTH.decompose()**2.0).value   # plain floats, units = ppt
NPLANETS = 1
RSUN_TO_REARTH = (c.R_sun / c.R_earth).decompose().value


def bin_at_resolution(wavelengths, R = 100):
    """
    Function that bins input wavelengths and transit depths (or any other
    observable, like flux) to a given resolution `R`. Useful for binning transit
    depths down to a target resolution on a transit spectrum.

    Parameters
    ----------
    wavelengths : np.array
        Array of wavelengths
    R : int
        Target resolution at which to bin (default is 100)
    method : string
        'mean' will calculate resolution via the mean --- 'median' via the
        median resolution of all points
        in a bin.
    Returns
    -------
    wout : np.array
        Wavelength of the given bin at resolution R.
    """
    # Sort wavelengths from lowest to highest:
    idx = np.argsort(wavelengths)
    ww = wavelengths[idx]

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
    return np.sort(wout)


# flux/flux_err were saved as astropy MaskedNDArrays with a broken (None)
# mask, which crashes matplotlib/numpy ops. Convert everything to plain
# float arrays and drop any non-finite points.
def _set_data(filename):
    global R

    hdu = fits.open(filename)

    good_wave = np.isfinite(hdu[1].data) == True

    data = {'time': np.asarray(hdu[-1].data, dtype=np.float64),
            'wave': np.asarray(hdu[1].data[good_wave], dtype=np.float64),
            'flux': np.asarray(hdu[3].data[:,good_wave], dtype=np.float64),
            'flux_err': np.asarray(hdu[4].data[:,good_wave], dtype=np.float64)}

    BINS = bin_at_resolution(hdu[1].data[good_wave], R=config.resolution)

    # mask bad wavelengths
    for i in range(len(BINS)-1):
        key = KEY_FMT.format(i)
        data[key] = {}

        wavestart = BINS[i]
        waveend   = BINS[i+1]

        sbin = np.where((wavestart <= hdu[1].data) &
                        (waveend   >  hdu[1].data) )[0]

        data[key]['lc'] = np.nansum(hdu[3].data[:,sbin], axis=1)
        data[key]['lc_err'] = np.sqrt(np.nansum(hdu[4].data[:,sbin]**2.0, axis=1))

        # normalized by post-transit baseline
        norm = np.nanmedian(data[key]['lc'][data['time'] > 60641.865])
        data[key]['lc'] = ((data[key]['lc'] / norm) - 1.0) * 1e3
        data[key]['lc_err'] = (data[key]['lc_err'] / norm) * 1e3

    hdu.close()
    return data, BINS

data, BINS     = _set_data(config.stellar_spectra)

# Plot the spectroscopic light curves ------------------
spec_lcs = np.zeros((len(BINS)-1, len(data['time'])))
for i in range(len(BINS)-1):
    key = KEY_FMT.format(i)
    spec_lcs[i] = np.array(data[key]['lc'])

plt.imshow(spec_lcs, aspect='auto', vmin=-6, vmax=6)
plt.xlabel('Time')
plt.ylabel('Wavelength')
plt.colorbar()
if config.savefig:
    plt.savefig(os.path.join(OUTPUTDIR,
                             "spectroscopic_lcs_{0}_R{1}.png".format(config.inst,
                                                                     config.resolution)), dpi=400,
                bbox_inches='tight')


# Setup the exoplanet fit ------------------

# Calculate exposure time from the observations ----------------
TEXP = np.nanmedian(np.diff(data['time']))

# define the transit model -----------------

def depth_duration_model(x, y, yerr, use_gp=config.use_gp):
    """Transit + quadratic baseline + SHO Gaussian Process, all in ppt.

    The out-of-transit baseline is modeled in two pieces:
      * a quadratic in time (mean + linear + quadratic) for the slow,
        visit-long trend (e.g. stellar rotation, which at P_rot ~ 5 d is
        smooth over a 7.5 hr visit and can't be constrained by a GP), and
      * a stochastically-driven SHO GP for correlated noise on
        ~minutes-to-hours timescales (granulation, detector systematics).
    The GP is the *only* likelihood: it is conditioned on the residuals
    y - (transit + baseline).
    """
    # Scaled time in [-1, 1] for the polynomial. np.vander on raw MJD
    # (~6e4, squared ~4e9) is numerically hopeless.
    x_ref   = 0.5 * (x.min() + x.max())
    x_scale = 0.5 * (x.max() - x.min())
    xs      = (x - x_ref) / x_scale
    A       = np.vstack([xs, xs**2]).T   # constant term is `mean` below

    with pm.Model() as model:

        # Stellar / limb darkening ---------------------------------------
        r_star = R_STAR
        m_star = M_STAR
        u_star = xo.QuadLimbDark("u_star")
        star   = xo.LimbDarkLightCurve(u_star)

        # Planet -------------------------------------------------------
        b  = B
        t0 = T0

        log_period   = np.log(PERIOD)
        log_depth    = pm.Normal("log_depth", mu=np.log(DEPTH), sigma=1.0, shape=NPLANETS)
        log_duration = np.log(T14)

        duration = T14
        period   = PERIOD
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

        # Baseline: mean + linear + quadratic in scaled time (ppt) ------
        mean  = pm.Normal("mean", mu=0.0, sd=1.0)
        trend = pm.Normal("trend", mu=0.0, sd=1.0, shape=2)
        bkg   = mean + tt.dot(A, trend)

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
            log_sigma_sho = pm.Normal("log_sigma_sho", mu=LOG_SIGMA_SHO, sd=0.5)
            log_rho_sho   = pm.Bound(pm.Normal, upper=np.log(x.max() - x.min()))(
                                "log_rho_sho", mu=LOG_RHO_SHO, sd=0.5)

            kernel = terms.SHOTerm(sigma=tt.exp(log_sigma_sho),
                                   rho=tt.exp(log_rho_sho),
                                   Q=1.0 / np.sqrt(2.0))

            gp = GaussianProcess(kernel, t=x, yerr=yerr_tot)
            gp.marginal("obs", observed=resid)   # the one and only likelihood
            gp_pred = gp.predict(resid)
        else:
            # No GP: independent Gaussian (white) noise around
            # transit + quadratic baseline
            pm.Normal("obs", mu=transit + bkg, sd=yerr_tot, observed=y)
            gp_pred = tt.zeros_like(resid)

        # Optimization: baseline -> transit -> (GP noise) -> everything -----
        # Fitting the transit before freeing the GP stops the GP from
        # "explaining" the transit dip on the first pass.
        map_soln = model.test_point

        if config.jitter:
            map_soln = pmx.optimize(start=map_soln, vars=[mean, trend, log_sigma_jit])
        else:
            map_soln = pmx.optimize(start=map_soln, vars=[mean, trend])

        map_soln = pmx.optimize(start=map_soln, vars=[log_depth])

        if config.use_gp:
            if config.jitter:
                map_soln = pmx.optimize(start=map_soln, vars=[log_sigma_sho, log_rho_sho, log_sigma_jit])
            else:
                map_soln = pmx.optimize(start=map_soln, vars=[log_sigma_sho, log_rho_sho])

        map_soln = pmx.optimize(start=map_soln, vars=[mean, trend, log_depth])
        map_soln = pmx.optimize(start=map_soln)

        extras = dict(zip(
            ["light_curves", "bkg", "gp_pred", "yerr"],
            pmx.eval_in_model([light_curves, bkg, gp_pred, yerr_tot], map_soln)))
        extras["use_gp"] = config.use_gp

        return model, map_soln, extras, orbit

# Plot the results
def plot_light_curve(soln, extras, x, y, yerr, title, binnum):

    transit = np.sum(extras["light_curves"], axis=-1)
    baseline = extras["bkg"] + extras["gp_pred"]   # out-of-transit systematics model

    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(10, 10), sharex=True)

    # Raw data with the full model and the baseline (trend + GP) alone
    ax = axes[0]
    ax.errorbar(x, y, yerr=yerr, fmt=".k", alpha=0.3, ms=2, lw=0.5, rasterized=True)
    ax.plot(x, extras["bkg"], color="C2", lw=1.5, label="quadratic trend")
    if extras["use_gp"]:
        ax.plot(x, baseline, color="C1", lw=1, label="trend + GP")
    ax.plot(x, baseline + transit, color="C0", lw=1.5, label="full model")
    ax.legend(fontsize=10, loc=3)
    ax.set_ylabel("Relative flux [ppt]")
    ax.set_title(title + ("  (trend + GP)" if extras["use_gp"] else "  (trend only, no GP)"))

    # Detrended data with the transit model
    ax = axes[1]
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

    np.save(os.path.join(OUTPUTDIR, FILEPREFIX.format(binnum)+"_data_model.npy"),
            {'time': x, 'lc': y, 'lc_err':yerr,
             'transit_model': transit, 'baseline_model': baseline}
            )

    if config.savefig:
        plt.savefig(os.path.join(OUTPUTDIR, FILEPREFIX.format(binnum)+"_lightcurves.png"),
                    dpi=300, bbox_inches='tight')
    else:
        plt.show()

    return

# Run the model (the white light curves are already in ppt from _set_data)
x1 = data['time']

for i in range(len(BINS)-1):
    print("--------------------------")
    print("| Fitting bin {0} |".format(i))
    print("--------------------------")
    key = KEY_FMT.format(i)
    y1  = data[key]['lc']
    e1  = data[key]['lc_err']

    good_data = ((np.isfinite(x1)) & (np.isfinite(y1)) & (np.isfinite(e1)))

    model1, map_soln1, extras1, orbit1 = depth_duration_model(x1[good_data],
                                                              y1[good_data],
                                                              e1[good_data])

    print("\nMAP solution:          {0}     BIN{1:03d}  ".format(config.inst, i))
    for name in ["ror", "r_pl_rade"]:
        print(name, np.round(map_soln1[name], 5))

    _ = plot_light_curve(map_soln1, extras1, x1, y1, e1, "{0}_R{1}_{2}".format(config.inst,
                                                                               config.resolution, key), i)


    with model1:
      trace = pmx.sample(tune   = config.tune,
                         draws  = config.draws,
                         start  = map_soln1,
                         chains = config.nchains,
                         cores  = config.ncores,
                         return_inferencedata=True,
                         random_seed=list(np.random.randint(0, 999999, config.nchains)))

    az.summary(trace).to_csv(os.path.join(OUTPUTDIR,
                                          FILEPREFIX.format(i) + '_summary.csv'))

    trace.to_dataframe().to_csv(os.path.join(OUTPUTDIR,
                                             FILEPREFIX.format(i) + '_trace.csv'))

    # Make the corner plot ---------------
    _ = corner.corner(trace)

    if config.savefig:
        plt.savefig(os.path.join(OUTPUTDIR, FILEPREFIX.format(i)+"_corner.png"),
                    dpi=300, bbox_inches="tight")
    else:
        plt.show()
