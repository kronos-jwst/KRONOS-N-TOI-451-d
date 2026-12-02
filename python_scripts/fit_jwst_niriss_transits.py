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
colors = ["#ffbc42", "#d81159", "#8f2d56", "#218380", "#73d2de"]

# Set some parameters ----------------------
config = ParseConfigFile("toi451db_niriss.config")

FILEPREFIX = "{0}_{1}_wlc_fit_v{2:02d}_{3}".format(config.target,
                                                   config.mission,
                                                   config.version,
                                                   config.inst)


# Planets TOI-451 d (commented out values are for TOI-451 b - NIRISS observations)
T0S     = np.zeros((config.nplanets, 2))
PERIODS = np.zeros((config.nplanets, 2))
RPS     = np.zeros((config.nplanets, 2))
T14S    = np.zeros((config.nplanets, 2))
IMPACTS = np.zeros((config.nplanets, 2))

for i in range(config.nplanets):
    T0S[i]     = getattr(config, f"t0_{i+1}")
    PERIODS[i] = getattr(config, f"per_{i+1}")
    RPS[i]     = getattr(config, f"rp_{i+1}")
    T14S[i]    = getattr(config, f"t14_{i+1}")
    IMPACTS[i] = getattr(config, f"b_{i+1}")


DEPTHS = (RPS[:,0] * u.Rearth) / (config.r_star[0] * u.Rsun)
DEPTHS = 1e3 * (DEPTHS.decompose()**2.0).value   # plain floats, units = ppt
RSUN_TO_REARTH = (c.R_sun / c.R_earth).decompose().value

# flux/flux_err were saved as astropy MaskedNDArrays with a broken (None)
# mask, which crashes matplotlib/numpy ops. Convert everything to plain
# float arrays and drop any non-finite points.
def _set_data(filename, order=1):
    hdu = fits.open(filename)

    if order == 1:
        good_wave = np.isfinite(hdu[1].data) == True
        data = {'time': hdu[-1].data,
                'wave': hdu[1].data[good_wave],
                'flux': hdu[3].data[:,good_wave],
                'flux_err': hdu[4].data[:,good_wave]}

        # mask bad wavelengths
        data['wlc'] = np.nansum(hdu[3].data, axis=1)
        data['wlc_err'] = np.sqrt(np.nansum(hdu[4].data**2.0, axis=1))

    elif order == 2:
        good_wave = np.isfinite(hdu[5].data) == True
        data = {'time': hdu[-1].data,
                'wave': hdu[5].data[good_wave],
                'flux': hdu[7].data[:,good_wave],
                'flux_err': hdu[8].data[:,good_wave]}

        # mask bad wavelengths
        data['wlc'] = np.nansum(hdu[7].data, axis=1)
        data['wlc_err'] = np.sqrt(np.nansum(hdu[8].data**2.0, axis=1))


    # normalized by post-transit baseline
    norm = np.nanmedian(data['wlc'][data['time'] > 60674.6])
    data['wlc'] = ((data['wlc'] / norm) - 1.0) * 1e3
    data['wlc_err'] = (data['wlc_err'] / norm) * 1e3

    hdu.close()

    # FITS arrays are big-endian (>f8); Theano only accepts native-endian floats
    data = {k: np.asarray(v, dtype=np.float64) for k, v in data.items()}

    return data

soss1     = _set_data(os.path.join(config.input_path, config.stellar_spectra), order=1)
soss2     = _set_data(os.path.join(config.input_path, config.stellar_spectra), order=2)

good_soss1 = ((np.isfinite(soss1['time'])) & (np.isfinite(soss1['wlc'])) & (np.isfinite(soss1['wlc_err'])))
good_soss2 = ((np.isfinite(soss2['time'])) & (np.isfinite(soss2['wlc'])) & (np.isfinite(soss2['wlc_err'])))


# Setup the exoplanet fit ------------------
T0_EXPECTED = np.zeros(config.nplanets)

for i in range(config.nplanets):
    expected_transit_times = xo.orbits.ttv.compute_expected_transit_times(soss1['time'].min(),
                                                                          soss1['time'].max(),
                                                                          PERIODS[i,0], T0S[i,0])
    T0_EXPECTED[i] = np.array([tts[0] for tts in expected_transit_times])


fig, (ax1, ax2) = plt.subplots(ncols=2, sharex=True, sharey=True, figsize=(10,4))
ax1.errorbar(soss1['time'], soss1['wlc'], yerr=soss1['wlc_err'], marker='.',
             color='k', linestyle='', alpha=0.2)
ax2.errorbar(soss2['time'], soss2['wlc'], yerr=soss2['wlc_err'], marker='.',
             color='k', linestyle='', alpha=0.2)
for ax in [ax1, ax2]:
    for i, tt_ in enumerate(T0_EXPECTED):
        label = getattr(config, f"planet_letter_{i+1}")
        ax.axvline(tt_, color=colors[i], zorder=10, lw=2)
        ax.text(s=label, x=tt_-0.02, y=np.nanpercentile(soss1['wlc'], 95),
                color=colors[i], fontweight='bold')
ax1.set_title('soss1')
ax2.set_title('soss2')
if config.savefig:
    plt.savefig(os.path.join(config.output_path, FILEPREFIX+"_lightcurves.png"),
                dpi=300, bbox_inches='tight')
else:
    plt.show()


# Calculate exposure time from the observations ----------------
TEXP = np.nanmedian(np.diff(soss1['time']))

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
x2, y2, e2 = soss2['time'][good_soss2], soss2['wlc'][good_soss2], soss2['wlc_err'][good_soss2]

model1, map_soln1, extras1, orbit1 = depth_duration_model(x1, y1, e1)
model2, map_soln2, extras2, orbit2 = depth_duration_model(x2, y2, e2, starting_map=map_soln1)

print("\nMAP solution:          soss1        soss2")
for name in ["t0", "duration", "b", "ror", "r_pl_rade"]:
    print("  {0:12s} {1:>11} {2:>11}".format(name, *[str(np.round(s[name], 5)) for s in (map_soln1, map_soln2)]))
print("  {0:12s} {1:>11} {2:>11}".format("T14 [hr]", *[str(np.round(24 * s["duration"], 3)) for s in (map_soln1, map_soln2)]))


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
_ = plot_light_curve(map_soln2, extras2, x2, y2, e2, "soss2")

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


# Make the corner plot ---------------
_ = corner.corner(trace1)

if config.savefig:
    plt.savefig(os.path.join(config.output_path, FILEPREFIX+"_soss_order1_wlc_corner.png"),
                dpi=300, bbox_inches="tight")
else:
    plt.show()

_ = corner.corner(trace2)

if config.savefig:
    plt.savefig(os.path.join(config.output_path, FILEPREFIX+"_soss_order2_wlc_corner.png"),
                dpi=300, bbox_inches="tight")
else:
    plt.show()
