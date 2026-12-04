# src/basemaps.py
"""OpenFreeMap vector basemaps for Folium maps.

OpenFreeMap (https://openfreemap.org/) serves free OpenStreetMap-based vector tiles
without an API key. Leaflet/Folium cannot draw vector tiles natively, so the styles
are rendered with MapLibre GL through the maplibre-gl-leaflet plugin.

Usage:
    m = folium.Map(location=[lat, lon], zoom_start=12, tiles=None)
    ...  # add the thematic layers
    add_openfreemap_basemaps(m, overlays={"POIs": marker_cluster})
"""

from branca.element import MacroElement
from jinja2 import Template

MAPLIBRE_VERSION = "5.24.1"
MAPLIBRE_LEAFLET_VERSION = "0.1.4"

OPENFREEMAP_STYLES = {
    "positron": "https://tiles.openfreemap.org/styles/positron",  # light, for thematic maps
    "liberty": "https://tiles.openfreemap.org/styles/liberty",    # OpenStreetMap-like
    "bright": "https://tiles.openfreemap.org/styles/bright",
}

OPENFREEMAP_ATTRIBUTION = (
    '<a href="https://openfreemap.org" target="_blank">OpenFreeMap</a> '
    '&copy; <a href="https://www.openmaptiles.org/" target="_blank">OpenMapTiles</a> '
    'Data from <a href="https://www.openstreetmap.org/copyright" target="_blank">OpenStreetMap</a>'
)


class _OpenFreeMapLayers(MacroElement):
    """Adds OpenFreeMap styles as Leaflet base layers (the first one is shown)."""

    _template = Template("""
        {% macro script(this, kwargs) %}
            var {{ this.get_name() }} = {};
            {% for label, url in this.styles %}
            {{ this.get_name() }}[{{ label|tojson }}] = L.maplibreGL({
                style: {{ url|tojson }},
                attribution: {{ this.attribution|tojson }}
            });
            {% endfor %}
            {{ this.get_name() }}[{{ this.styles[0][0]|tojson }}].addTo({{ this._parent.get_name() }});
            {% if this.control %}
            L.control.layers({{ this.get_name() }}, {
                {%- for label, layer in this.overlays %}
                {{ label|tojson }}: {{ layer }},
                {%- endfor %}
            }, {collapsed: {{ this.collapsed|tojson }}, position: "topright"})
                .addTo({{ this._parent.get_name() }});
            {% endif %}
        {% endmacro %}
    """)

    def __init__(self, styles, attribution, control, overlays, collapsed):
        super().__init__()
        self._name = "OpenFreeMapLayers"
        self.styles = styles
        self.attribution = attribution
        self.control = control
        self.overlays = overlays
        self.collapsed = collapsed


def add_openfreemap_basemaps(m, styles=("positron", "liberty"), labels=None, control=True,
                             overlays=None, collapsed=True, max_zoom=19):
    """Adds OpenFreeMap basemaps to a Folium map.

    Args:
        m (folium.Map): map created with ``tiles=None``.
        styles (tuple): OpenFreeMap style names; the first one is displayed by default.
        labels (tuple, optional): names shown in the layer control (default: "OpenFreeMap <Style>").
        control (bool): add a layer control to switch between the basemaps (use it instead of
            folium.LayerControl, which does not know these layers).
        overlays (dict, optional): {label: folium layer} listed as overlays in the same control.
            Call this function after those layers have been added to the map.
        collapsed (bool): whether the layer control starts collapsed.
        max_zoom (int): maximum zoom of the map; Leaflet plugins such as MarkerCluster need it,
            and raster tile layers usually provide it.

    Returns:
        folium.Map: the same map, for chaining.
    """
    labels = labels or tuple(f"OpenFreeMap {s.capitalize()}" for s in styles)
    m.options.setdefault("maxZoom", max_zoom)
    # Folium writes these dependencies after Leaflet, which the plugin requires
    m.default_js = list(m.default_js) + [
        ("maplibre_gl", f"https://cdn.jsdelivr.net/npm/maplibre-gl@{MAPLIBRE_VERSION}/dist/maplibre-gl.js"),
        ("maplibre_gl_leaflet",
         f"https://cdn.jsdelivr.net/npm/@maplibre/maplibre-gl-leaflet@{MAPLIBRE_LEAFLET_VERSION}/leaflet-maplibre-gl.js"),
    ]
    m.default_css = list(m.default_css) + [
        ("maplibre_gl_css", f"https://cdn.jsdelivr.net/npm/maplibre-gl@{MAPLIBRE_VERSION}/dist/maplibre-gl.css"),
    ]
    overlay_names = [(label, layer.get_name()) for label, layer in (overlays or {}).items()]
    m.add_child(_OpenFreeMapLayers(list(zip(labels, (OPENFREEMAP_STYLES[s] for s in styles))),
                                   OPENFREEMAP_ATTRIBUTION, control, overlay_names, collapsed))
    return m
