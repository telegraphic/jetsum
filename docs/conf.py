# Configuration file for the Sphinx documentation builder.
import html
import re
import sys
from pathlib import Path

from docutils import nodes
from docutils.parsers.rst import Directive

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))          # import jetsum from the repository for autodoc

# -- Project information -----------------------------------------------------
project = 'jetsum'
copyright = '2026, ESAM contributors'
author = 'ESAM contributors'
release = re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / 'pyproject.toml').read_text(), re.M).group(1)
version = release

# -- General configuration ---------------------------------------------------
extensions = [
    'myst_nb',
    'sphinx_rtd_theme',
    'sphinx_copybutton',
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',      # Google-style docstrings (Args:, Returns:)
    'sphinx.ext.mathjax',
    'sphinx.ext.viewcode',
]

# Notebooks are stored with their outputs, so the documentation builds without a GPU
nb_execution_mode = 'off'
nb_merge_streams = True

autodoc_mock_imports = ['cupy', 'hyperseti']
autodoc_member_order = 'bysource'
autodoc_typehints = 'description'
napoleon_google_docstring = True
napoleon_numpy_docstring = False

myst_heading_anchors = 3
myst_enable_extensions = ['dollarmath', 'amsmath', 'colon_fence']
myst_fence_as_directive = ['mermaid']

exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', '**.ipynb_checkpoints']

# -- Options for HTML output -------------------------------------------------
html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']
html_css_files = ['extra.css']
html_js_files = ['https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js', 'mermaid_init.js']


class _MermaidDirective(Directive):
    """Render ```mermaid fences and .. mermaid:: blocks with client-side Mermaid.js."""

    has_content = True

    def run(self):
        code = html.escape('\n'.join(self.content))
        return [nodes.raw('', f'<pre class="mermaid">\n{code}\n</pre>', format='html')]


def setup(app):
    app.add_directive('mermaid', _MermaidDirective)
