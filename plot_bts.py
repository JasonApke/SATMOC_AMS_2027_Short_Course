import numpy as np
import matplotlib.pyplot as plt

def plot_bts(wn,bt):
    # wn: 1D wavenumbers (cm^-1), bt: 1D brightness temperatures (K), same length
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(wn, bt, lw=0.8)
    ax.set_xlabel('Wavelength (µm)')
    ax.set_ylabel('Brightness Temperature (K)')

    # Objects that will follow the mouse (hidden until the mouse enters the axes)
    vline = ax.axvline(wn[0], color='k', lw=0.8, ls='--', visible=False)
    dot, = ax.plot([wn[0]], [bt[0]], 'o', color='C3', ms=5, visible=False)
    label = ax.annotate('', xy=(wn[0], bt[0]), xytext=(8, 8), textcoords='offset points',
                        bbox=dict(boxstyle='round', fc='white', alpha=0.85), visible=False)

    def nearest(x):
        """Index of the channel closest to the mouse x-position."""
        return np.nanargmin(np.abs(wn - x))

    def on_move(event):
        # Hide everything when the mouse leaves the axes
        if event.inaxes is not ax or event.xdata is None:
            if vline.get_visible():
                for a in (vline, dot, label):
                    a.set_visible(False)
                fig.canvas.draw_idle()
            return

        i = nearest(event.xdata)
        x, y = wn[i], bt[i]
        vline.set_xdata([x, x])
        dot.set_data([x], [y])
        label.xy = (x, y)
        label.set_text(f'{x:.2f} µm\n{y:.2f} K')

        # Put the label on the left of the line in the right half of the plot, so it stays visible
        right_half = x > np.mean(ax.get_xlim())
        label.xyann = (-8, 8) if right_half else (8, 8)
        label.set_ha('right' if right_half else 'left')

        for a in (vline, dot, label):
            a.set_visible(True)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect('motion_notify_event', on_move)

    # The readout under the figure shows the data value too
    ax.format_coord = lambda x, y: f'ν = {wn[nearest(x)]:.2f} µm   BT = {bt[nearest(x)]:.2f} K'

    plt.show()