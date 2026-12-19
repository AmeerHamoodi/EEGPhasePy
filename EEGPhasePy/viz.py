'''
EEGPhasePy visualization module

The visualization module consists of helper functions for plotting
phase histograms and pre-trigger/post-trigger waveforms

matplotlib is imported lazily inside each plotting function so that importing
EEGPhasePy (or ``EEGPhasePy.estimators``) does not pull in pyplot or a GUI
backend.
'''
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Tuple

import numpy as np
import numpy.typing as npt

from .utils.check import (
    _check_bool,
    _check_real_array,
    _check_real_number,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

#: Any color matplotlib accepts: a name, hex string or RGB(A) tuple
ColorType = Any


_UNIT_SCALES = {
    'V': (1e6, 'μV'),
    'mV': (1e3, 'μV'),
    'uV': (1.0, 'μV'),
    'μV': (1.0, 'μV'),
}


def _get_figure_and_axes(ax: Optional[Axes],
                         **subplot_kw) -> Tuple[Figure, Axes]:
    '''
    Return ``(fig, ax)``. If ``ax`` is None, a new pyplot figure is created
    (the caller owns it and should ``plt.close`` it when done); otherwise the
    given axes and its parent figure are used.
    '''
    if ax is None:
        import matplotlib.pyplot as plt
        fig = plt.figure()
        ax = fig.add_subplot(111, **subplot_kw)
        return fig, ax
    projection = subplot_kw.get('projection')
    if projection is not None and getattr(ax, 'name', None) != projection:
        raise ValueError(
            "ax must be created with projection='%s'" % projection)
    return ax.figure, ax


def plot_topomap(topomap_data: npt.ArrayLike,
                 positions: npt.ArrayLike,
                 ax: Optional[Axes] = None) -> Figure:
    '''
    Plot the average voltage topography across trigger events

    The voltage field is smoothly interpolated between channel positions and
    displayed within a schematic head outline.

    Parameters
    ----------
    topomap_data : array_like (n_triggers, n_channels)
        Voltage values at t=0 for each trigger and channel
    positions : array_like (n_channels, 2)
        The 2D location of each channel, in the same order as
        ``topomap_data`` columns
    ax : matplotlib.axes.Axes | None
        Axes to draw into. If None (default), a new pyplot figure is created;
        close it with ``plt.close(fig)`` when done.

    Returns
    -------
    figure : matplotlib.figure.Figure
        The figure containing the average voltage topography
    '''
    from matplotlib.patches import Circle, PathPatch
    from matplotlib.path import Path
    from scipy.interpolate import RBFInterpolator

    topomap_data = _check_real_array(
        topomap_data, 'topomap_data', contents='voltage values', ndim=(2,))
    positions = _check_real_array(positions, 'positions',
                                  contents='coordinates', ndim=(2,))

    if topomap_data.shape[0] == 0:
        raise ValueError('topomap_data must contain at least one trigger')
    if topomap_data.shape[1] < 3:
        raise ValueError('At least three channel positions are required')
    if positions.shape != (topomap_data.shape[1], 2):
        raise ValueError(
            'positions must have shape (n_channels, 2) and match '
            'topomap_data')
    if len(np.unique(positions, axis=0)) != len(positions):
        raise ValueError('positions must not contain duplicate coordinates')
    if np.linalg.matrix_rank(positions - positions[0]) < 2:
        raise ValueError('positions must not be collinear')

    mean_voltage = np.mean(topomap_data, axis=0)
    if not np.all(np.isfinite(mean_voltage)):
        raise ValueError('average voltage values must be finite')

    color_limit = np.max(np.abs(mean_voltage))
    if color_limit == 0:
        color_limit = 1
    levels = np.linspace(-color_limit, color_limit, 64)

    centered_positions = positions - positions.mean(axis=0)
    position_radius = np.max(np.linalg.norm(centered_positions, axis=1))
    head_radius = 1.0
    sensor_positions = centered_positions * (0.9 / position_radius)

    grid_axis = np.linspace(-1.1, 1.1, 128)
    grid_x, grid_y = np.meshgrid(grid_axis, grid_axis)
    grid_points = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    interpolator = RBFInterpolator(
        sensor_positions, mean_voltage, kernel='thin_plate_spline')
    voltage_grid = interpolator(grid_points).reshape(grid_x.shape)
    outside_head = grid_x**2 + grid_y**2 > head_radius**2
    voltage_grid[outside_head] = np.nan

    if ax is None:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = ax.figure
    contour = ax.contourf(
        grid_x, grid_y, voltage_grid,
        levels=levels, cmap='RdYlBu_r', extend='both')
    ax.contour(
        grid_x, grid_y, voltage_grid,
        levels=np.linspace(-color_limit, color_limit, 9),
        colors='black', linewidths=0.45, alpha=0.65)
    ax.scatter(
        sensor_positions[:, 0], sensor_positions[:, 1],
        c=mean_voltage, cmap='RdYlBu_r',
        vmin=-color_limit, vmax=color_limit,
        edgecolors='black', linewidths=0.4, s=14)

    ax.add_patch(Circle(
        (0, 0), head_radius, fill=False, edgecolor='black', linewidth=1.2))
    ax.plot([-0.08, 0, 0.08], [head_radius, 1.09, head_radius],
            color='black', linewidth=1.2)
    ear_vertices = [
        (-head_radius, 0.18),
        (-1.09, 0.14),
        (-1.09, -0.14),
        (-head_radius, -0.18),
    ]
    ear_codes = [
        Path.MOVETO, Path.CURVE3, Path.CURVE3, Path.LINETO,
    ]
    for direction in (-1, 1):
        vertices = [(direction * x, y) for x, y in ear_vertices]
        ax.add_patch(PathPatch(
            Path(vertices, ear_codes),
            fill=False, edgecolor='black', linewidth=1.2))

    ax.set_aspect('equal')
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_axis_off()
    fig.colorbar(contour, ax=ax, label='Voltage')

    return fig


def plot_polar_histogram(phase_data: npt.ArrayLike,
                         bin_width: float = 22.5,
                         color: ColorType = (3/255, 148/255, 252/255),
                         edge_color: ColorType = (0/255, 98/255, 255/255),
                         density: bool = False,
                         show_mean_vector: bool = True,
                         target_phase: Optional[float] = None,
                         ax: Optional[Axes] = None) -> Figure:
    '''
    Plot the polar histogram for an array of phases

    Parameters
    -----------
    phase_data : array_like (n_phases,)
        The phases to construct a histogram out of. Must be in radians
    bin_width : float | int
        The width of each bin in degrees. Must be > 0 and divide 360 evenly
        (e.g. 10, 15, 22.5, 30, 45)
    color : color
        The fill color of the histogram bars. Passed straight to matplotlib,
        so any matplotlib color format is accepted (named color, hex string,
        or RGB(A) tuple); invalid values raise matplotlib's ``ValueError``.
        Defaults to blue.
    edge_color : color
        The edge/outline color of the histogram bars. Same format as
        ``color``. Defaults to dark blue.
    density : bool
        If True, bar heights are the proportion of phases in each bin (bars
        sum to 1) instead of raw counts. Defaults to False
    show_mean_vector : bool
        If True (default), draw the mean resultant vector as an arrow whose
        length is the resultant length R (scaled to the tallest bar) and
        print R and the circular mean in the title
    target_phase : float | None
        If given (radians), mark the target phase with a dashed radial line
    ax : matplotlib.projections.polar.PolarAxes | None
        Polar axes to draw into. If None (default), a new pyplot figure is
        created; close it with ``plt.close(fig)`` when done.

    Returns
    --------
    figure : matplotlib.figure.Figure
        The figure containing the polar histogram
    '''
    bin_width = _check_real_number(bin_width, 'bin_width', positive=True)
    density = _check_bool(density, 'density')
    show_mean_vector = _check_bool(show_mean_vector, 'show_mean_vector')
    if target_phase is not None:
        target_phase = _check_real_number(target_phase, 'target_phase')

    phase_data = _check_real_array(phase_data, 'phase_data',
                                   contents='phases', ndim=(1,))
    n_bins = 360 / bin_width
    if not np.isclose(n_bins, round(n_bins)):
        raise ValueError(
            'bin_width must divide 360 evenly (got %r, which gives %.3f '
            'bins)' % (bin_width, n_bins))
    n_bins = int(round(n_bins))

    degrees_full_circle = np.mod(np.rad2deg(phase_data), 360)
    edges = np.linspace(0, 360, n_bins + 1)
    counts, edges = np.histogram(degrees_full_circle, bins=edges)
    heights = counts / max(counts.sum(), 1) if density else counts
    centers = np.deg2rad((edges[:-1] + edges[1:]) / 2)

    fig, ax = _get_figure_and_axes(ax, projection='polar')
    ax.bar(centers, heights, width=np.deg2rad(bin_width), bottom=0.0,
           alpha=0.8, facecolor=color, edgecolor=edge_color, linewidth=2)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

    r_max = np.max(heights) if len(heights) and np.max(heights) > 0 else 1

    if target_phase is not None:
        ax.plot([target_phase, target_phase], [0, r_max],
                color='black', linestyle='--', linewidth=1.5,
                label='Target phase')

    if show_mean_vector and len(phase_data) > 0:
        resultant = np.mean(np.exp(1j * phase_data))
        r_length = np.abs(resultant)
        mean_angle = np.angle(resultant)
        ax.annotate('', xy=(mean_angle, r_length * r_max), xytext=(0, 0),
                    arrowprops=dict(arrowstyle='->', color='black',
                                    linewidth=2))
        ax.set_title('R = %.2f, mean = %.1f°'
                     % (r_length, np.rad2deg(mean_angle) % 360))

    return fig


def plot_waveform_average(waveforms: npt.ArrayLike,
                          fs: int,
                          t_trigger: int,
                          show_std: bool = True,
                          color: ColorType = (0/255, 98/255, 255/255),
                          std_color: Optional[ColorType] = None,
                          units: Optional[str] = None,
                          error: str = 'std',
                          show_trigger: bool = True,
                          xlabel: Optional[str] = 'Time (s)',
                          ylabel: Optional[str] = None,
                          title: Optional[str] = None,
                          ax: Optional[Axes] = None) -> Figure:
    '''
    Plot the average waveform with an error band around the mean

    Parameters
    ----------
    waveforms : array_like (n_trigger_segments, n_time)
        A 2D array containing some pre-trigger and post-trigger waveform
        content
    fs : int
        The sampling rate of the data
    t_trigger : int
        The sample number that corresponds to `t = 0`
    show_std : bool
        Defaults to True. Whether to show the error band (see ``error``)
    color : color
        The color of the mean waveform line and (by default) the error band.
        Passed straight to matplotlib, so any matplotlib color format is
        accepted; invalid values raise matplotlib's ``ValueError``.
    std_color : color | None
        The color of the error band. If None, uses ``color``.
    units : 'V' | 'mV' | 'uV' | None
        The units of ``waveforms``. Data in V or mV are converted to μV and
        the y-axis is labelled in μV. If None (default), the data are plotted
        unscaled and the y-axis is labelled "Amplitude". Units are never
        guessed from the data.
    error : 'std' | 'sem'
        The error band: standard deviation (``ddof=1``) or standard error of
        the mean. Defaults to 'std'
    show_trigger : bool
        If True (default), draw a dashed vertical line at t = 0
    xlabel, ylabel, title : str | None
        Axis labels and title. ``ylabel=None`` uses a label derived from
        ``units``
    ax : matplotlib.axes.Axes | None
        Axes to draw into. If None (default), a new pyplot figure is created;
        close it with ``plt.close(fig)`` when done.

    Returns
    --------
    waveform_figure : matplotlib.figure.Figure
        The figure containing the waveform plot
    '''
    show_std = _check_bool(show_std, 'show_std')
    show_trigger = _check_bool(show_trigger, 'show_trigger')
    waveforms = _check_real_array(waveforms, 'waveforms',
                                  contents='voltage samples', ndim=(2,))

    if units is None:
        scale, unit_label = 1.0, None
    elif units in _UNIT_SCALES:
        scale, unit_label = _UNIT_SCALES[units]
    else:
        raise ValueError("units must be one of %s or None, got %r"
                         % (sorted(_UNIT_SCALES), units))
    if error not in ('std', 'sem'):
        raise ValueError("error must be 'std' or 'sem', got %r" % (error,))

    waveform_data = waveforms * scale
    n_trials = waveform_data.shape[0]

    mean_waveform = np.mean(waveform_data, axis=0)
    if n_trials > 1:
        spread = np.std(waveform_data, axis=0, ddof=1)
        if error == 'sem':
            spread = spread / np.sqrt(n_trials)
    else:
        spread = np.zeros_like(mean_waveform)

    time_data = (np.arange(len(mean_waveform)) - t_trigger) / fs

    _std_color = std_color if std_color is not None else color

    fig, ax = _get_figure_and_axes(ax)
    ax.plot(time_data, mean_waveform, color=color, alpha=1)
    if show_std:
        ax.fill_between(time_data, mean_waveform - spread,
                        mean_waveform + spread, alpha=0.2, color=_std_color)
    if show_trigger:
        ax.axvline(0, color='black', linestyle='--', linewidth=1)

    if ylabel is None:
        ylabel = ('Amplitude (%s)' % unit_label) if unit_label \
            else 'Amplitude'
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)

    return fig
