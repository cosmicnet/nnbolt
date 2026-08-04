"""Configure the NNBOLT Sphinx site.

Build with ``sphinx-build -W -b html docs docs/_build/html`` from the repository
root.
"""

project = "NNBOLT"
author = "Lyle Hopkins"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
]

autodoc_mock_imports = ["torch"]
exclude_patterns = ["_build", "work-orders/WO-*"]
html_theme = "furo"
napoleon_numpy_docstring = True
root_doc = "index"
source_suffix = {
    ".md": "markdown",
    ".rst": "restructuredtext",
}
