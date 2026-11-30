A control face and panel: ``de-twin serve --control [--gui]`` and ``de-twin gui`` serve a
browser panel to change the sample, design one, replay a dataset and drive the microscope
(through de_microscope's column interface, with its stage map and column viewer when it is
installed) while the twin feeds DE-MC, deapi or SerialEM. The same panel is a Jupyter
widget (``de_twin.widget.TwinPanel``, ``de-twin[gui]``) and mounts in de-shell apps
(``de_twin.shell_actions``). ``de_twin.control.TwinControl`` is its Python client,
``de_twin.microscope.connect`` gives de_microscope's column interface on any twin, and
``de_twin.testing.served_twin`` serves a twin on free ports for automation tests.
