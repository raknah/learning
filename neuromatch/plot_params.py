plt.rcParams.update({
    'figure.dpi': 150,
    'figure.figsize': (15, 7),
    'figure.facecolor': 'white',

    # minimal spines
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.edgecolor': '#333333',
    'axes.linewidth': 1.0,

    # subtle grid, behind data
    'axes.grid': True,
    'axes.axisbelow': True,
    'grid.linestyle': '--',
    'grid.alpha': 0.3,
    'grid.color': '#999999',

    # typography
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica Neue', 'Arial', 'DejaVu Sans'],
    'axes.titlepad': 15,   # default is ~6
    'axes.titlesize': 21,
    'axes.titleweight': 'bold',
    'axes.labelpad': 12,   # default is ~4
    'axes.labelsize': 15,
    'axes.labelcolor': '#333333',
    'xtick.color': '#555555',
    'ytick.color': '#555555',

    # color cycle for multiple lines
    'axes.prop_cycle': plt.cycler(color=[
        "#008883", "#FF0000","#C1C700", "#DDAA52", "#99889D", "#705A47"
    ]),
})