# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

# EEGPhasePy is imported from the installed package: install it with
# ``pip install -e ".[docs]"`` (Read the Docs installs it too)
project = 'EEGPhasePy'
copyright = '2026, EEGPhasePy Authors'
author = 'EEGPhasePy Authors'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinxcontrib.bibtex',
    'sphinx.ext.intersphinx',
    'sphinx.ext.doctest',
    'sphinx_gallery.gen_gallery',
    'matplotlib.sphinxext.plot_directive',
]

intersphinx_mapping = {
    'python': ('https://docs.python.org/3/', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    'scipy': ('https://docs.scipy.org/doc/scipy/', None),
    'mne': ('https://mne.tools/stable/', None),
    'statsmodels': ('https://www.statsmodels.org/stable/', None),
}

sphinx_gallery_conf = {
    'examples_dirs': '../examples',   # path to your example scripts
    'gallery_dirs': 'gallery_examples',  # path to where to save gallery
    'ignore_pattern': r"(^|/)(GALLERY_HEADER\.rst|__init__\.py)$",
    'plot_gallery': True,
    "thumbnail_size": (160, 112),
    "filename_pattern": r"\.py$",
    # where minigallery directives look up which examples use an object
    'backreferences_dir': 'gen_modules/backreferences',
    'doc_module': ('EEGPhasePy',),
}

# autosummary_generate = True
autodoc_typehints = "description"

templates_path = ['_templates']
exclude_patterns = ['gen_modules']

bibtex_bibfiles = ['references.bib']
bibtex_default_style = 'unsrt'

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'sphinx_rtd_theme'

