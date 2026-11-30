Design your own specimen: specimen files (YAML/JSON: holder, preparation, film, seed,
options, an optional base preset, plugins and CIF materials) work anywhere a specimen name
goes (``--specimen my.yaml``, ``DigitalTwin(specimen=...)``, the deapi property, the control
panel); ``de-twin specimen new | options | preview`` writes a commented template, lists every
option and renders an overview. New preparations register with ``register_preparation``
(entry-point group ``de_twin.specimens``, ``DE_TWIN_PLUGINS`` or ``plugins:`` in a file), and
their options are validated, listed and saved like the built-in ones. The built-in
``thickness_map`` preparation makes a specimen from an image.
