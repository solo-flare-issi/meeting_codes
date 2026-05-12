"""
Tools for Solar Orbiter Major Flare Campaign
"""
import astropy.time
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import sunpy.map
import sunpy_soar  # This registers the SOAR client

from astropy.coordinates import SkyCoord
from astropy.visualization import ImageNormalize
from astropy.visualization.wcsaxes import WCSAxes
from sunpy.net import Fido, attrs as a
from sunpy.time import parse_time

__all__ = ['make_fov_quicklook']


def make_fov_quicklook(obstime, plot_time=None, filename=None, path=None):
    """
    Make a quicklook plot of Solar Orbiter fields of view.

    Parameters
    ----------
    obstime: can be parsed by `sunpy.time.parse_time`
    plot_time: can be parsed by `sunpy.time.parse_time`, optional
        Time in the interval at which to make the plot. By default, this
        will be the start of the interval.
    filename: path-like, optional
        The filename to save the figure to.
    path: path-like, optional
        Path to download the data to.
    """
    obstime = parse_time(obstime)
    # Download needed data
    # NOTE: Why can't we query the L2 HRI data?
    l2_query = (
        a.soar.Product('EUI-FSI174-IMAGE') | 
        a.soar.Product('SPICE-N-RAS') |
        a.soar.Product('PHI-HRT-BLOS')
    ) & a.Level(2)
    q = Fido.search(
        a.Time(obstime[0], end=obstime[1]),
        a.soar.Product('EUI-HRIEUV174-IMAGE') | l2_query,
    )
    files = []
    if plot_time is None:
        plot_time = obstime[0]
    for _q in q['soar']:
        if _q:
            idx_close = np.argmin(astropy.time.Time(_q['Start time']) - plot_time)
            _file = Fido.fetch(_q[idx_close], path='data')
            files.append(_file)
        else:
            files.append(None)
    # Build needed maps
    # NOTE: Slicing this way because the SPICE file is >2D
    m_hri, m_fsi = sunpy.map.Map(files[:2])
    # NOTE: We only care about the SPICE FoV so the exact slice chosen does not matter
    m_spice = sunpy.map.Map(files[2])[0]
    # NOTE: Constructing the PHI map here on its own because it can be missing
    if files[3] is not None:
        m_phi = sunpy.map.Map(files[3])
    else:
        m_phi = None
    # Crop FSI to close-ish to the Sun
    delta_offset = m_fsi.rsun_obs*1.1
    crop_corners = SkyCoord(
        Tx=0, Ty=0, unit='arcsec', frame=m_fsi.coordinate_frame
    ).spherical_offsets_by(
        delta_offset*[-1,1], delta_offset*[-1,1],
    )
    m_fsi_crop = m_fsi.submap(crop_corners[0], top_right=crop_corners[1])
    # Reproject FSI to Earth observer
    earth = sunpy.coordinates.get_earth(m_fsi_crop.date)
    earth_wcs = sunpy.map.make_fitswcs_header(
        (600,600),
        SkyCoord(0, 0, unit='arcsec', frame=sunpy.coordinates.Helioprojective(observer=earth)),
        scale=u.Quantity(m_fsi_crop.scale),
        instrument=m_fsi_crop.instrument,
        telescope=m_fsi_crop.meta['TELESCOP'],
        wavelength=m_fsi_crop.wavelength,
        exposure=m_fsi_crop.exposure_time,
        unit=m_fsi_crop.unit,
    )
    m_fsi_crop.meta['rsun_ref'] = earth_wcs['rsun_ref']
    with sunpy.coordinates.SphericalScreen(m_fsi.observer_coordinate, only_off_disk=True):
        m_fsi_crop_earth = m_fsi_crop.reproject_to(earth_wcs)
    # Plot
    map_list = [m_hri, m_phi, m_spice]
    map_labels = ['HRI', 'PHI', 'SPICE']
    bodies = [('Earth', earth), ('Solar Orbiter', m_fsi.observer_coordinate)]
    fig, axes = plt.subplot_mosaic(
        [
            ['.',     'fsi', 'fsi_earth'],
            ['orbit', 'fsi', 'fsi_earth'],
            ['orbit', 'hri', 'phi'],
            ['.',     'hri', 'phi'],
        ],
        figsize=(21,14),
        layout='constrained',
        per_subplot_kw={
            'orbit': {'projection': 'polar'},
            'fsi': {'projection': m_fsi_crop},
            'fsi_earth': {'projection': m_fsi_crop_earth},
            'hri': {'projection': m_hri},
            'phi': {'projection': m_phi},
        }
    )
    # Position plot
    for label, coord in bodies:
        l, = axes['orbit'].plot(coord.lon.to('rad'), coord.radius.to('AU'), 'o', label=label, markersize=10)
        axes['orbit'].plot([coord.lon.to_value('rad'), 0], [coord.radius.to_value('AU'), 0], ls='--', color=l.get_color())
    axes['orbit'].plot(0, 0, marker='o', markersize=25, color='yellow')
    axes['orbit'].set_theta_zero_location("S")
    axes['orbit'].set_rlabel_position(90)
    axes['orbit'].set_rlim(0, 1.3)
    axes['orbit'].legend(frameon=False)
    axes['orbit'].set_title(f'Solar Orbiter Major Flare Campaign \n {m_fsi.date.utc.iso}')
    # FSI
    m_fsi_crop.plot(axes=axes['fsi'], title=r'EUI FSI 174 $\mathrm{\AA}$')
    with sunpy.coordinates.SphericalScreen(m_fsi.observer_coordinate, only_off_disk=True):
        for i, m in enumerate(map_list):
            if m is not None:
                # NOTE: Purposefully not using draw_extent here because it represents any off-limb parts of the extent
                # as being behind the limb (presumably because of the screen)
                for j, edge in enumerate(sunpy.map.map_edges(m)):
                    axes['fsi'].plot_coord(m.wcs.pixel_to_world(*edge.T), color=f'C{2+i}', lw=2, label=map_labels[i] if j==0 else None)
    m_fsi_crop.draw_grid(axes=axes['fsi'])
    m_fsi_crop.draw_limb(axes=axes['fsi'])
    m_fsi_crop_earth.draw_limb(axes=axes['fsi'], color='C0', label='Earth Limb', lw=2)
    axes['fsi'].legend(loc='upper right')
    # FSI Earth View
    m_fsi_crop_earth.plot(axes=axes['fsi_earth'], title=r'EUI FSI 174 $\mathrm{\AA}$ (Earth view)')
    with sunpy.coordinates.SphericalScreen(m_fsi.observer_coordinate, only_off_disk=True):
        for i, m in enumerate(map_list):
            if m is not None:
                m.draw_extent(axes=axes['fsi_earth'], color=f'C{2+i}', lw=2)
    m_fsi_crop_earth.draw_grid(axes=axes['fsi_earth'])
    m_fsi_crop_earth.draw_limb(axes=axes['fsi_earth'])
    m_fsi_crop.draw_limb(axes=axes['fsi_earth'], color='C1', label='Solar Orbiter Limb', lw=2)
    axes['fsi_earth'].legend(loc='upper right')
    # HRI
    m_hri.plot(axes=axes['hri'], title=r'EUI HRI 174 $\mathrm{\AA}$')
    # PHI
    if m_phi is not None:
        m_phi.plot(axes=axes['phi'],
                   cmap='hmimag',
                   title='PHI LOS Magnetogram',
                   norm=ImageNormalize(vmin=-1.5e3, vmax=1.5e3, clip=False))
    for key in ['fsi_earth', 'fsi', 'phi', 'hri']:
        # This check is necessary because an axis is not a WCSAxes instance
        # if the data are missing.
        if isinstance(axes[key], WCSAxes):
            for c in axes[key].coords:
                c.set_axislabel(' ')
    if filename is not None:
        fig.savefig(filename, dpi=200)
    return fig
